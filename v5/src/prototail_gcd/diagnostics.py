"""Read-only observers for the two ImageNet100 Kaggle runners."""
import platform
import sklearn
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def cpu(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def summary(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return np.quantile(a, [0, .25, .5, .75, 1]).tolist() if a.size else []


def encode(obj):
    if isinstance(obj, (np.ndarray, np.integer, np.floating, np.bool_)):
        return np.asarray(obj).tolist()
    return str(obj)


def hist(x, classes):
    return np.bincount(np.asarray(x, dtype=np.int64), minlength=classes)


def pack(*columns):
    return torch.stack([col.detach().to(torch.int32) for col in columns], dim=1)


def combine(batches, width):
    if not batches:
        return np.empty((0, width), dtype=np.int32)
    return cpu(torch.cat(batches))


class Observer:
    def __init__(self):
        self.enabled = True
        self.disabled_events = set()
        # Set False by setup() for runs without a ProtoTail module; every later
        # event is a no-op instead of raising on missing attributes.
        self.active = True

    @torch.no_grad()
    def __call__(self, event, *args):
        if not self.enabled or event in self.disabled_events:
            return
        if not self.active and event != "setup":
            return
        try:
            if event == 'begin':
                used=sum(f.stat().st_size for f in self.root.iterdir() if f.is_file())
                free=shutil.disk_usage(self.root).free
                if used >= 126*1024**2 or free < 512*1024**2:
                    if not self.compact:
                        print('[diagnostics] storage guard: keeping summaries and class counts; skipping new sample traces and feature snapshots.',flush=True)
                    self.compact=True
                if used >= 158*1024**2 or free < 128*1024**2:
                    print('[diagnostics] storage guard: disabling diagnostics to preserve training output space.',flush=True)
                    self.enabled=False
                    return
            getattr(self, event)(*args)
        except Exception as exc:
            self.disabled_events.add(event)
            if event in ('eval_end','eval_batch','train_end'):
                self.enabled=False
                for attr in ('eval_rows','part_stats','visits','bank','inline'):
                    getattr(self,attr,[]).clear()
            if event in ('setup', 'begin') or isinstance(exc, OSError):
                self.enabled = False
            print(f'[diagnostics] {event} disabled: {exc!r}', file=sys.stderr, flush=True)
            traceback.print_exc(limit=2)

    def log(self, filename, record):
        with (self.root / filename).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, default=encode, separators=(',', ':')) + '\n')

    def npz(self, name, **data):
        # Atomic files, including on a session cut at an arbitrary epoch.
        path = self.root / name
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f, **data)
        os.replace(tmp, path)

    def setup(self, output, run, dataset, model, config, args, optimizers, teacher):
        # These diagnostics track the prototype bank; runs without a ProtoTail
        # plugin (r1/r2/hw/m1/m2) have nothing to track. Returning early keeps a
        # harmless AttributeError out of every such log.
        if not hasattr(model, "prototail"):
            print("[diagnostics] skipped: no ProtoTail module in this run", flush=True)
            self.active = False
            return
        self.active = True
        self.root = Path(output) / (run + '.diagnostics')
        if self.root.exists():
            self.root=self.root.with_name(self.root.name + '-' + str(time.time_ns()))
        self.root.mkdir(exist_ok=False, parents=True)
        self.compact=False
        shutil.copyfile(Path(__file__).with_name('diagnostics_posthoc.py'), self.root/'posthoc.py')
        self.k = dataset.num_classes
        self.known = len(dataset.known_class_ids)
        self.init = model.prototail.prototypes.prototypes.detach().clone()
        self.optimizers = optimizers
        self.start_time = time.monotonic()
        dist = dataset.evaluation_loaders['distribution'].dataset
        train = getattr(dist, 'base_dataset', None)
        test = getattr(dataset.evaluation_loaders['test'].dataset, 'base_dataset', None)
        # These diagnostics were written for the ImageNet wrapper, which exposes
        # base_dataset.targets_arr/img_paths. Other adapters (CUB) do not, and a
        # missing audit must not stop training.
        if train is None or test is None or not hasattr(train, 'targets_arr') or not hasattr(train, 'img_paths'):
            print('[diagnostics] skipped: dataset does not expose targets_arr/img_paths', flush=True)
            self.active = False
            return
        self.truth = train.targets_arr.copy()
        self.labeled = np.zeros(len(self.truth), dtype=bool)
        self.labeled[dist.labeled_indices] = True
        counts = hist(self.truth, self.k)
        self.promo = np.full(len(self.truth), -1, np.int32)
        self.seen_during_bank = set()
        self.used_for_promo_id = set()
        self.writes_all = np.zeros((2, self.k), np.int64)
        self.last_bank = cpu(self.init).copy()
        self.n_eval_cache = 0
        self.npz('split.npz', train_truth=self.truth, original_labeled=self.labeled,
                 test_truth=test.targets_arr, train_counts=counts, test_counts=hist(test.targets_arr, self.k))
        # A compact split fingerprint; no reads of image pixel data.
        def paths(ds):
            return ['/'.join(Path(x).parts[-3:]) for x in ds.img_paths]
        tr, te = paths(train), paths(test)
        self.npz('paths.npz',train_relative_path=np.asarray(tr),test_relative_path=np.asarray(te))
        def digest(ds, names):
            return hashlib.sha256(''.join(f'{n}\t{y}\n' for n,y in zip(names, ds.targets_arr)).encode()).hexdigest()
        self.log('run.jsonl', dict(run=run, python=platform.python_version(), sklearn=sklearn.__version__, argv=sys.argv, config=config, args=vars(args), teacher=teacher is not None,
                 torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                 input_bundle_sha256='a2fca9072293161be42cf0825a32ff18b2e1311f9ba64b06468ce340a401b88f',
                 device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                 seed=torch.initial_seed(), working_dir=os.getcwd(),
                 train_digest=digest(train,tr), test_digest=digest(test,te),
                 n_classes=self.k, known_classes=self.known, measured_IR=float(counts.max()/counts.min()),
                 labeled_counts=hist(self.truth[self.labeled],self.k), train_duplicates=len(tr)-len(set(tr)),
                 test_duplicates=len(te)-len(set(te)), same_named_train_test_paths=len(set(tr)&set(te)),
                 note='Path diagnostics are not pixel deduplication. Truth is indexed by split-local sample ID for retrospective reporting only.'))
        self.log('schema.jsonl',dict(
            visits=['training_sample_id','effective_training_target','original_labeled'],
            bank=['training_sample_id','global_top1','fused_top1','confidence_times_10000','passes_actual_strict_threshold'],
            eval=['split_sample_id','true_id','global_top1','global_conf_x10000','part_top1','fused_top1','fused_conf_x10000'],
            inline=['training_sample_id','view0_pred','view1_pred','conf0_x10000','conf1_x10000','valid0','valid1'],
            mapping='eval npz kmeans is the ORIGINAL raw cluster ID. hungarian maps cluster ID to true class independently per split/epoch. Output IDs and true novel IDs are distinct.',
            writes='actual per-batch, per-target assignments; known/source=original labels, unlabeled/source=confidence rule, destination may be known',
            quartiles='[min,p25,median,p75,max]', feature_cache='test only, exact KMeans input dtype. Halves are normalized global / local times common normalization. Epochs 35 and 100.'))
        print(f'[diagnostics] {self.root} | actual IR={counts.max()/counts.min():.2f}', flush=True)

    def begin(self, epoch):
        self.ep = epoch + 1
        self.clock = time.monotonic()
        self.visits, self.bank, self.inline = [], [], []
        self.writes = np.zeros((2,self.k), np.int64)
        self.batch_no = 0
        self.eval_rows = []
        self.part_stats = []
        self.inline_on = False
        self.grad = {}
        self.batch_obs = []
        self.lr = {n:[g['lr'] for g in opt.param_groups] for n,opt in self.optimizers.items()}

    def visit(self, batch, output, ctx):
        mask = batch.original_labeled_mask if batch.original_labeled_mask is not None else batch.labeled_mask
        self.visits.append(pack(batch.sample_ids,batch.known_targets,mask))
        self.batch_no += 1
        if self.batch_no not in (1, 32, 64):
            return
        v=output.auxiliary['prototail']
        logits=v['global_logits'].detach().float()
        pred=logits.argmax(1)
        t=ctx.get('teacher_logits')
        self.batch_obs.append(dict(batch=self.batch_no, global_std=float(logits.std()),
            part_std=float(v['part_scores'].detach().float().std()),
            teacher_student_top1_agreement=float((pred==t.argmax(1)).float().mean()) if t is not None else None,
            teacher_student_logit_rmse=float((logits-t.float()).square().mean().sqrt()) if t is not None else None))

    def gradients(self, model, scaler):
        if self.batch_no != 1:
            return
        scale=scaler.get_scale() if scaler is not None else 1.0
        keys=('prototail.parts.queries','prototail.prototypes.gate_logits',
              'classification_head.last_layer.weight_v','contrastive_backbone.blocks.11.norm1.weight')
        for n,v in model.named_parameters():
            if n in keys:
                self.grad[n]=float(v.grad.detach().float().norm()/scale) if v.grad is not None else None
        self.grad['amp_scale_before_step']=scale

    def inline_targets(self, batch, mask, promoted_ids, p0, p1, c0, c1, v0, v1):
        ids=batch.sample_ids[mask]
        # Engine already masks all promoted IDs as labeled on these runners.
        if ids.numel()!=p0.numel():
            ids=ids[[int(i) not in promoted_ids for i in cpu(ids)]]
        self.inline.append(pack(ids,p0,p1,(10000*c0.float()).round(),(10000*c1.float()).round(),v0,v1))
        self.inline_on=True

    def bank_route(self, batch, mask, logits, confidence, destinations, threshold):
        self.bank.append(pack(batch.sample_ids[mask],logits.detach().argmax(-1)[mask],destinations[mask],
                    (10000*confidence[mask].float()).round(), (confidence>threshold)[mask]))

    def wrote(self, source, cls):
        self.writes[source,cls]+=1

    def selector(self, event, store):
        state=store.export_state()
        pairs=[(i,int(c)) for i,c in state.items() if self.promo[i]<0]
        for i,c in pairs:
            self.promo[i]=c
        ids=np.asarray([i for i,_ in pairs],dtype=np.int64)
        labels=np.asarray([c for _,c in pairs],dtype=np.int32)
        known=labels<self.known
        self.npz(f'promotion-{self.ep:03}.npz',id=ids,target=labels)
        novel_purity = {}
        for target in np.unique(labels[~known]):
            truth=self.truth[ids[labels==target]]
            bins=hist(truth,self.k)
            novel_purity[int(target)]={'n':len(truth),'majority_true_id':int(bins.argmax()),'purity':float(bins.max()/len(truth))}

        self.log('selector.jsonl',dict(epoch=self.ep,event=event,novel_purity=novel_purity,accepted_by_target=hist(labels,self.k),
              known_promotions_true_novel=int(np.sum(self.truth[ids[known]]>=self.known)),
              known_promotions_correct=int(np.sum(self.truth[ids[known]]==labels[known])),
              novel_promotions_true_known=int(np.sum(self.truth[ids[~known]]<self.known))))

    def d2_clusters(self, ids, unlabeled, labels, preds, known, stability, silhouettes, dbi, prev):
        self.npz(f'd2-{self.ep:03}.npz',id=ids[unlabeled],cluster=labels[unlabeled],
                 output_top1=preds[unlabeled].argmax(axis=1),known_clusters=sorted(known),
                 stability=stability,silhouettes=silhouettes,dbi=dbi,previous=np.nan if prev is None else prev)

    def frequencies(self, logits, raw):
        # Unsorted output-column soft counts before rank reassignment.
        probs=logits-logits.max(axis=1,keepdims=True)
        np.exp(probs,out=probs); probs/=probs.sum(axis=1,keepdims=True)
        self.log('frequency.jsonl',dict(epoch=self.ep,column_soft_count=probs.sum(0),estimated_before_known_override=raw))

    def train_end(self, model, context, method, metrics):
        visits=combine(self.visits,3); bank=combine(self.bank,5); inline=combine(self.inline,7)
        self.visits.clear(); self.bank.clear(); self.inline.clear()
        if not self.compact:
            self.npz(f'train-{self.ep:03}.npz', visits=visits, bank=bank, inline=inline)
        b=model.prototail.prototypes
        p=cpu(b.prototypes).astype(np.float32,copy=False)
        init=cpu(self.init); g=cpu(b.gates()).astype(np.float32)
        w=g/g.sum(1,keepdims=True)
        same=(p==init).all((1,2))
        drift=np.linalg.norm(p-self.last_bank,axis=(1,2))
        self.last_bank=p.copy(); self.writes_all+=self.writes
        freq=context.get('estimated_frequencies')
        target=cpu(b.target_capacities(freq)) if freq is not None else None
        active=cpu(b._topk_mask(b.gates())).astype(int)
        self.npz(f'classes-{self.ep:03}.npz', original_labeled_writes=self.writes[0],
                unlabeled_writes=self.writes[1], cumulative_writes=self.writes_all,
                equal_to_init=same, cos_init=(p*init).sum(-1), epoch_delta=drift,
                proto_slot_cos=p@p.transpose(0,2,1), gates=g, normalize_eval_weights=w,
                hard_mask=active, frequency=cpu(freq) if freq is not None else [], capacity=target if target is not None else [],
                visits_by_true_class=hist(self.truth[visits[:,0]],self.k),
                global_top1=hist(bank[:,1],self.k), fused_top1=hist(bank[:,2],self.k),
                pass_conf=hist(bank[bank[:,4]==1,2],self.k))
        ids=bank[:,0]; dest=bank[:,2]; passed=bank[:,4].astype(bool)
        label=self.promo[ids]; is_d2=label>=self.known
        self.seen_during_bank.update(ids[is_d2].tolist())
        self.used_for_promo_id.update(ids[is_d2 & passed & (dest==label)].tolist())
        visits_d2=self.promo[visits[:,0]]>=self.known
        report=dict(epoch=self.ep,lr=self.lr,grad_first_batch=self.grad,sampled_batches=self.batch_obs,
                loss=metrics,seconds_to_train_end=time.monotonic()-self.clock,
                class_ids_still_initial=np.flatnonzero(same),bank_visits=len(ids),
                unlabeled_actual_writes=self.writes[1].sum(),bank_unique_ids=len(np.unique(ids)),
                d2_total_unique=int((self.promo>=self.known).sum()),
                d2_visits=int(visits_d2.sum()), d2_unique_visited_this_epoch=len(np.unique(visits[visits_d2,0])),
                d2_seen_during_open_window=len(self.seen_during_bank),
                d2_ever_written_to_assigned_id=len(self.used_for_promo_id),
                d2_rejected=np.sum(is_d2 & ~passed), d2_same=np.sum(is_d2 & passed & (dest==label)),
                d2_other_novel=np.sum(is_d2 & passed & (dest!=label) & (dest>=self.known)),
                d2_to_known=np.sum(is_d2 & passed & (dest<self.known)),
                inline_visits=len(inline),inline_valid_views=int(inline[:,5:].sum()),
                inline_view_disagreement=np.mean(inline[:,1]!=inline[:,2]) if len(inline) else None,
                nonfinite_losses=[k for k,v in metrics.items() if not np.isfinite(v)])
        report['free_disk_mib']=round(shutil.disk_usage(self.root).free/1024**2)
        report['compact_storage_mode']=self.compact
        if torch.cuda.is_available():
            report['cuda_peak_allocated_mib_since_start']=round(torch.cuda.max_memory_allocated()/1024**2,1)
            report['cuda_peak_reserved_mib_since_start']=round(torch.cuda.max_memory_reserved()/1024**2,1)
        self.log('train.jsonl',report)
        if self.ep in (1,31,51,61,62) or self.ep%5==0:
            print(f'[diagnostics] ep={self.ep} novel bank at init={same[self.known:].sum()}/{self.k-self.known}; '
                  f'unlabeled visits passing bank rule={int(passed.sum())}/{len(ids)}; '
                  f'D2 unique ever written to assigned ID={len(self.used_for_promo_id)}',flush=True)

    def eval_batch(self, ids, targets, output, method):
        v=output.auxiliary['prototail']; gl=v['global_logits']; ps=v['part_scores']
        fused=gl+float(method.config.get('part_weight',.5))*ps
        temp=float(method.config.get('temperature',.1))
        gc,gi=(gl.float()/temp).softmax(-1).max(-1)
        fc,fi=(fused.float()/temp).softmax(-1).max(-1)
        self.eval_rows.append(pack(ids.to(gl.device),targets.to(gl.device),gi,(gc*10000).round(),ps.argmax(-1),fi,(fc*10000).round()))
        # Reduce over patches immediately. Only 3 values per statistic per image.
        parts=v['parts'].detach().float(); att=v['attention'].detach().float()
        cos=(parts@parts.transpose(1,2))[:,[0,0,1],[1,2,2]]
        peaks=att.argmax(-1)
        self.part_stats.append(torch.cat((cos, -(att*att.clamp_min(1e-12).log()).sum(-1),peaks.float()),1))

    def eval_end(self, split, features, predicted, metrics):
        rows=combine(self.eval_rows,7); stats=cpu(torch.cat(self.part_stats))
        self.eval_rows.clear(); self.part_stats.clear()
        y=rows[:,1]; counts=np.zeros((self.k,self.k),dtype=np.int64)
        np.add.at(counts,(predicted,y),1)
        dim=int(max(predicted.max(),y.max())+1)
        pi,t=linear_sum_assignment(counts[:dim,:dim].max()-counts[:dim,:dim]);mapping=np.full(self.k,-1);mapping[pi]=t
        if not self.compact:
            self.npz(f'{split}-{self.ep:03}.npz',rows=rows,kmeans=predicted,hungarian=mapping,
                 confusion_pred_by_true=counts, slot_cos_entropy_peak=stats.astype(np.float16))
        novel=y>=self.known
        rec=dict(epoch=self.ep,split=split,metrics=metrics,
                 novel_images_global_predict_known=int((rows[novel,2]<self.known).sum()),
                 novel_images_fused_predict_known=int((rows[novel,5]<self.known).sum()),n_novel=int(novel.sum()),
                 global_output_coverage=len(np.unique(rows[:,2])),part_output_coverage=len(np.unique(rows[:,4])),
                 kmeans_hungarian_accuracy_fraction=float(np.mean(mapping[predicted]==y)),
                 slot_pair_cosine=summary(stats[:,:3]),attention_entropy=summary(stats[:,3:6]),
                 all_slots_peak_same_patch=float(np.mean((stats[:,6:]==stats[:,6:7]).all(1))))
        self.log('per-class-eval.jsonl',dict(epoch=self.ep,split=split,gt_count=counts.sum(0),hungarian=mapping,
                  correct_by_true=hist(y[mapping[predicted]==y],self.k),
                  global_raw_output_counts=hist(rows[:,2],self.k),
                  fused_raw_output_counts=hist(rows[:,5],self.k),
                  local_raw_output_counts=hist(rows[:,4],self.k),
                  true_to_known_global=hist(y[rows[:,2]<self.known],self.k),
                  fused_conf_by_truth_sum=np.bincount(y,weights=rows[:,6]/10000,minlength=self.k)))
        if split=='test' and self.ep in (35,100) and not self.compact:
            # Exact features already consumed by KMeans. No additional forward or fit.
            path=self.root/f'test_features-{self.ep:03}.npy'
            if features.nbytes<=32*1024**2 and shutil.disk_usage(self.root).free>features.nbytes+512*1024**2:
                with path.with_suffix('.partial').open('wb') as f: np.save(f,features,allow_pickle=False)
                os.replace(path.with_suffix('.partial'),path)
                rec['feature_file']=path.name
            else:
                rec['feature_file']='skipped: size/free-space limit'
        self.log('evaluation.jsonl',rec)

audit=Observer()
