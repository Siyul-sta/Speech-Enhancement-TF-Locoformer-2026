# Kaggle external-only speech enhancement continuation. No course train data in optimizer.
import sys, os, time, json, csv, random, subprocess, shutil, tarfile, zipfile, hashlib, math, urllib.request, urllib.parse, importlib.util
from collections import deque
from pathlib import Path
from functools import lru_cache
START=time.monotonic()
BUDGET_SECONDS=34200  # LAUNCHER_BUDGET
EXPECT_RESUME=False  # LAUNCHER_RESUME
SESSION_INDEX=1  # LAUNCHER_SESSION
DEADLINE=START+BUDGET_SECONDS-180
ROOT=Path('/kaggle/temp/external_tf')
OUT=Path('/kaggle/working/external_tf_v2')
REF='648b6418798794905697c07b5b2d6658d49c91d6'
REPO='https://github.com/Siyul-sta/Speech-Enhancement-TF-Locoformer-2026.git'
SEED=20261212
NOISE_NAMES=['DKITCHEN','DLIVING','OHALLWAY','OOFFICE','PSTATION','PCAFETER','PRESTO','STRAFFIC','TBUS','NPARK']

def log(*args): print(*args,flush=True)
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)
def atomic_torch(path,obj):
    import torch
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)
def download(url,dest,deadline=None):
    deadline = min(DEADLINE-300, deadline or DEADLINE-300)
    if dest.exists(): return
    for attempt in range(3):
        try:
            if time.monotonic()>deadline-20: raise RuntimeError('Insufficient time to download')
            tmp=dest.with_suffix(dest.suffix+'.part')
            req=urllib.request.Request(url,headers={'User-Agent':'external-speech-training/1.0'})
            with urllib.request.urlopen(req,timeout=45) as src,tmp.open('wb') as out:
                while True:
                    if time.monotonic()>deadline-10: raise TimeoutError('Budget nearly exhausted')
                    chunk=src.read(1024*1024)
                    if not chunk: break
                    out.write(chunk)
            tmp.replace(dest); return
        except Exception as e:
            log('Download retry',attempt+1,url,str(e)); tmp=dest.with_suffix(dest.suffix+'.part'); tmp.unlink(missing_ok=True)
            if time.monotonic()>deadline-20: break
            time.sleep(2**attempt)
    raise RuntimeError(f'Download failed: {url}')

def parquet_urls(repo, split, config=None):
    endpoint='https://datasets-server.huggingface.co/parquet?'+urllib.parse.urlencode({'dataset':repo})
    with urllib.request.urlopen(endpoint,timeout=30) as r: obj=json.load(r)
    rows=[x for x in obj.get('parquet_files',[]) if x['split']==split and (config is None or x['config']==config)]
    if not rows: raise RuntimeError(f'No parquet files for {repo}/{config}/{split}')
    return sorted({x['url'] for x in rows})

def parquet_audio(url, folder, deadline):
    import pyarrow.parquet as pq
    folder.mkdir(parents=True,exist_ok=True)
    archive=folder/'shard.parquet'; download(url,archive,deadline)
    count=0
    try:
        pf=pq.ParquetFile(archive)
        if 'audio' not in pf.schema_arrow.names: raise RuntimeError('Missing audio column')
        for batch in pf.iter_batches(batch_size=16,columns=['audio']):
            if time.monotonic()>deadline: break
            for item in batch.column(0).to_pylist():
                if not isinstance(item,dict) or not item.get('bytes'): continue
                # libsndfile detects codec from headers; never trust remote path as a filesystem path.
                dst=folder/f'{count:06d}.audio'; dst.write_bytes(item['bytes']); count+=1
    finally: archive.unlink(missing_ok=True)
    return count

def external_data():
    data=ROOT/'external'; data.mkdir(parents=True,exist_ok=True)
    # Cap data setup to 50 minutes or 20% of a short session. Rotate shards across sessions.
    cutoff=min(DEADLINE-900,time.monotonic()+min(3000,BUDGET_SECONDS*.20))
    provenance=[]; groups={}
    specs=[('en','openslr/librispeech_asr','train.100','clean',6),('ko','Bingsu/zeroth-korean','train',None,3),('musan','corypaik/musan','train','noise',2)]
    # First collect one shard from every source, then expand speech diversity.
    queues={}
    for label,repo,split,config,cap in specs:
        try:
            urls=parquet_urls(repo,split,config); offset=((SESSION_INDEX-1)*cap)%len(urls)
            queues[label]=(urls[offset:]+urls[:offset])[:cap]
        except Exception as e: log('PARQUET LIST FAILED',label,repr(e)); queues[label]=[]
    def add_shard(label,url,deadline):
        folder=data/label/hashlib.sha256(url.encode()).hexdigest()[:12]
        try:
            count=parquet_audio(url,folder,deadline)
            if count: provenance.append({'source':label,'url':url,'files':count})
            log('SHARD',label,count,url)
        except Exception as e: log('SHARD FAILED',label,repr(e))
    for label in ('en','ko','musan'):
        if queues[label] and time.monotonic()<cutoff-60:
            add_shard(label,queues[label].pop(0),min(cutoff,time.monotonic()+420))
    # DNS5 subset, streaming extract (no full 39GB download), hard time cap.
    dns=data/'dns'; dns.mkdir(exist_ok=True)
    blob=f'noise_fullband/datasets_fullband.noise_fullband.audioset_{(SESSION_INDEX-1)%7:03d}.tar.bz2'
    url='https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset/'+blob
    end=min(cutoff,time.monotonic()+300); count=0
    if end>time.monotonic()+30:
        try:
            with urllib.request.urlopen(url,timeout=30) as response, tarfile.open(fileobj=response,mode='r|bz2') as arc:
                for m in arc:
                    if time.monotonic()>end or count>=500: break
                    if m.isfile() and m.name.lower().endswith(('.wav','.flac')) and 1000<m.size<25_000_000:
                        with arc.extractfile(m) as src: (dns/f'{count:05d}.audio').write_bytes(src.read())
                        count+=1
        except Exception as e: log('DNS SUBSET',repr(e))
    if count: provenance.append({'source':'dns','url':url,'files':count})
    # Keep several real environmental recordings from the original working source.
    demand=data/'demand'; demand.mkdir(exist_ok=True)
    for name in ['OOFFICE','PCAFETER','STRAFFIC','NPARK','DKITCHEN']:
        if time.monotonic()>cutoff-60: break
        archive=data/(name+'_16k.zip'); url='https://zenodo.org/records/1227121/files/'+archive.name+'?download=1'
        try:
            download(url,archive,min(cutoff,time.monotonic()+100))
            with zipfile.ZipFile(archive) as z:
                members=sorted(x for x in z.namelist() if x.lower().endswith('.wav'))
                first=next((x for x in members if Path(x).name.lower()=='ch01.wav'),members[0])
                with z.open(first) as src: (demand/(name+'.audio')).write_bytes(src.read())
            provenance.append({'source':'demand','url':url,'files':1})
        except Exception as e: log('DEMAND FAILED',name,repr(e))
        finally: archive.unlink(missing_ok=True)
    # Round-robin remaining shards, never consume the whole GPU budget on downloads.
    while any(queues.values()) and time.monotonic()<cutoff-90:
        for label in ('en','ko','musan'):
            if queues[label] and time.monotonic()<cutoff-90:
                add_shard(label,queues[label].pop(0),min(cutoff,time.monotonic()+360))
    for label in ('en','ko','musan','dns','demand'):
        files=sorted((data/label).rglob('*.audio')); groups[label]=[p for p in files if p.stat().st_size>1000]
    counts={k:len(v) for k,v in groups.items()}
    log('EXTERNAL DATA COUNTS',counts)
    atomic_json(OUT/'data_provenance.json',{'session':SESSION_INDEX,'sources':provenance,'counts':counts,'course_train_used':False,'course_validation_used_for_gradient':False,'source_model_commit':REF})
    if sum(counts[k] for k in ('en','ko'))<1500 or min(counts['en'],counts['ko'])<100:
        raise RuntimeError('Insufficient bilingual external speech; no silent MiniLibriSpeech fallback')
    if sum(counts[k] for k in ('musan','dns','demand'))<30 or sum(counts[k]>0 for k in ('musan','dns','demand'))<2:
        raise RuntimeError('Insufficient external noise diversity; stopping rather than repeating V1')
    return groups

def rms(a):
    import numpy as np
    return float(np.sqrt(np.mean(a.astype('float64')**2)))

def mix(clean,noise,rng):
    import numpy as np
    # Training-only random gain and SNR, keeping clean/noisy targets aligned.
    clean=clean.astype(np.float32); noise=noise.astype(np.float32)
    snr=float(rng.uniform(0,20) if rng.random()<0.75 else rng.uniform(-5,30)); gain=10**(float(rng.uniform(-30,-14))/20)
    clean=clean*(gain/max(rms(clean),1e-7)); noise=noise*(gain*10**(-snr/20)/max(rms(noise),1e-7))
    x=clean+noise
    scale=min(1.0,0.95/max(float(np.max(np.abs(x))),float(np.max(np.abs(clean))),1e-7))
    return (x*scale).astype(np.float32),(clean*scale).astype(np.float32),snr

def crop(a,length,rng):
    import numpy as np
    if len(a)<length:
        a=np.tile(a,math.ceil(length/max(1,len(a)))) if len(a) else np.zeros(length,dtype=np.float32)
    i=int(rng.integers(0,len(a)-length+1)); return a[i:i+length]

def self_test():
    import numpy as np
    rng=np.random.default_rng(42); a=rng.normal(size=48000).astype(np.float32); b=rng.normal(size=48000).astype(np.float32)
    x,z,s=mix(a,b,rng); actual=20*np.log10(rms(z)/rms(x-z))
    assert abs(s-actual)<1e-4 and len(x)==len(z)==48000 and abs(x).max()<=0.951
    assert crop(a[:10],48000,rng).shape==(48000,)
    print('SELF_TEST PASS: aligned targets, requested SNR, length and peak')

# The following pairing and PCM16/PESQ metric routines match V1.

def audio_map(root):
    d={}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.suffix.lower()=='.wav':
            key=p.relative_to(root).with_suffix('').as_posix().casefold()
            if key in d: raise ValueError(f'Duplicate WAV key: {key}')
            d[key]=p
    return d

def pairs(split, expected):
    root=DATA/split
    n=audio_map(root/'noisy'); c=audio_map(root/'clean')
    if len(n)!=expected or len(c)!=expected:
        raise ValueError(f'{split}: noisy={len(n)}, clean={len(c)}, expected {expected}')
    manifest=root/'samples.csv'
    if manifest.exists():
        def resolve(raw, side, mapping):
            raw=raw.replace(chr(92),'/').strip()
            path=Path(raw)
            candidates=[root/raw,DATA/raw,root/side/raw,root/side/path.name]
            known=set(mapping.values())
            for p in candidates:
                if p in known: return p
            matches=[p for p in known if p.name.casefold()==path.name.casefold()]
            if len(matches)==1: return matches[0]
            raise ValueError(f'Cannot resolve unique {side} file: {raw}')
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        if rows and {'noisy_path','clean_path'}.issubset(rows[0]):
            result=[(str(i),resolve(r['noisy_path'],'noisy',n),resolve(r['clean_path'],'clean',c)) for i,r in enumerate(rows)]
            if len(result)!=expected or len({r[1] for r in result})!=expected or len({r[2] for r in result})!=expected: raise ValueError('Manifest pair count or uniqueness mismatch')
            return result
    if set(n)!=set(c): raise ValueError(f'{split}: matching filenames differ and no usable manifest')
    return [(str(i),n[k],c[k]) for i,k in enumerate(sorted(n))]

def read(p):
    x,sr=sf.read(str(p),dtype='float32');
    if sr!=16000 or x.ndim!=1 or len(x)!=48000 or not np.isfinite(x).all(): raise ValueError(f'Unexpected waveform: {p}, {sr}, {x.shape}')
    return x

def quantize(x):
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError('nonfinite output')
    return (np.clip(np.floor(x*32768),-32768,32767)/32768).astype(np.float32)

def limit(x):
    return x*min(1.,0.99/max(float(np.max(np.abs(x))),1e-9))

def metrics(c,y):
    y=quantize(y)
    p=float(pesq(16000,c,y,'wb')); s=float(10*np.log10((np.sum(c.astype('float64')**2)+1e-12)/(np.sum((c-y).astype('float64')**2)+1e-12)))
    if not np.isfinite([p,s]).all(): raise ValueError('nonfinite metrics')
    return p,s



def main():
    global np, torch, sf, pesq, DATA
    import numpy as np
    import torch
    import soundfile as sf
    import torch.nn.functional as F
    if not torch.cuda.is_available(): raise RuntimeError('GPU required; do not fall back to CPU')
    log('GPU:',torch.cuda.get_device_name(0),'budget_seconds:',BUDGET_SECONDS)
    ROOT.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'source'
    subprocess.run(['git','clone',REPO,str(source)],check=True,timeout=240)
    subprocess.run(['git','-C',str(source),'checkout',REF],check=True,timeout=60)
    subprocess.run([sys.executable,'-m','pip','install','rotary-embedding-torch==0.6.1','pesq==0.0.4','einops','soundfile','scipy','tqdm','packaging'],check=True,timeout=480)
    if importlib.util.find_spec("pyarrow") is None: subprocess.run([sys.executable,"-m","pip","install","pyarrow"],check=True,timeout=300)
    from pesq import pesq
    from scipy.signal import resample_poly
    sys.path.insert(0,str(source))
    from enhancer import TFLocoformerEnhancer
    tf=TFLocoformerEnhancer(device='cuda'); model=tf.model
    payload=torch.load(tf.ckpt_path,map_location='cpu',weights_only=True)
    # Course validation is held out; no call to pairs('train',...) anywhere.
    mount=Path('/kaggle/input')
    roots=[p.parent for p in mount.rglob('validation') if p.is_dir() and (p/'clean').is_dir() and (p/'noisy').is_dir() and (p.parent/'train').is_dir()]
    if len(roots)!=1: raise RuntimeError('Attach exactly one speech-data-private dataset with validation/clean and validation/noisy')
    DATA=roots[0]; val=pairs('validation',164)
    # Read-only evaluation. Clean never appears in optimizer or external sample generation.
    validation=[(key,read(n),read(c)) for key,n,c in val]
    groups=external_data()
    @lru_cache(maxsize=128)
    def load_clean(p):
        x,sr=sf.read(str(p),dtype='float32'); x=x.mean(axis=1) if x.ndim>1 else x
        if sr!=16000:
            g=math.gcd(sr,16000); x=resample_poly(x,16000//g,sr//g).astype(np.float32)
        if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid external speech file')
        return x
    def sample(step,idx):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,SESSION_INDEX,step,idx]))
        noise_groups=[k for k in ('musan','dns','demand') if groups[k]]
        for _ in range(60):
            try:
                lang='ko' if rng.random()<0.55 else 'en'; files=groups[lang]
                speech=load_clean(files[int(rng.integers(len(files)))])
                if len(speech)<48000:
                    # Zero pad speech rather than repeat phonemes periodically.
                    pos=int(rng.integers(0,48000-len(speech)+1)); z=np.zeros(48000,np.float32); z[pos:pos+len(speech)]=speech
                else: z=crop(speech,48000,rng)
                ng=groups[noise_groups[int(rng.integers(len(noise_groups)))]]
                n=crop(load_clean(ng[int(rng.integers(len(ng)))]),48000,rng)
                if rng.random()<0.25:
                    ng2=groups[noise_groups[int(rng.integers(len(noise_groups)))]]
                    n2=crop(load_clean(ng2[int(rng.integers(len(ng2)))]),48000,rng)
                    n=n/max(rms(n),1e-6)+0.5*n2/max(rms(n2),1e-6)
                if rms(z)>0.003 and rms(n)>1e-5: return mix(z,n,rng)[:2]
            except (ValueError,RuntimeError,OSError): continue
        raise RuntimeError('External sample generation repeatedly failed')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    # No mixed precision by default: rotary/complex STFT numerical compatibility takes priority.
    EVAL_EVERY=320; SAVE_EVERY=80
    opt=None
    win=torch.hann_window(tf.win_length,device='cuda')
    wins={n:torch.hann_window(n,device='cuda') for n in (256,512,1024)}
    def forward(x):
        orig=x.shape[-1]; pad=(-orig)%tf.hop_length; x=F.pad(x,(0,pad)) if pad else x
        energy=x.square().mean(-1,keepdim=True); norm=torch.where(energy>0,energy.clamp_min(1e-12).rsqrt(),torch.ones_like(energy))
        s=torch.stft(x*norm,tf.n_fft,tf.hop_length,tf.win_length,window=win,center=True,return_complex=True)
        e=model(s.transpose(1,2).contiguous())[:,0].transpose(1,2).contiguous()
        return torch.istft(e,tf.n_fft,tf.hop_length,tf.win_length,window=win,center=True,length=x.shape[-1])[:,:orig]/norm
    # Compact learned PESQ predictor. Real PESQ targets come exclusively from external mixtures.
    # Separate critic holdout, only enable the generator term if recent predictions are calibrated.
    critic=torch.nn.Sequential(torch.nn.Linear(32,64),torch.nn.SiLU(),torch.nn.Linear(64,32),torch.nn.SiLU(),torch.nn.Linear(32,1),torch.nn.Sigmoid()).cuda()
    critic_opt=torch.optim.AdamW(critic.parameters(),lr=1e-3)
    replay=deque(maxlen=4096); holdout=deque(maxlen=160); critic_ready=False
    def features(y,z):
        scale=z.square().mean(-1,keepdim=True).clamp_min(1e-6).sqrt()
        a=torch.stft(y/scale,512,128,512,window=wins[512],return_complex=True); b=torch.stft(z/scale,512,128,512,window=wins[512],return_complex=True)
        am=a.abs(); bm=b.abs(); diff=torch.log1p(am)-torch.log1p(bm)
        def bands(t): return F.adaptive_avg_pool1d(t.mean(-1).unsqueeze(1),8).squeeze(1)
        return torch.cat([bands(diff.abs()),bands(diff.relu()),bands((-diff).relu()),bands((a-b).abs()/(bm+1.0))],dim=1).clamp(0,10)
    def learn_critic(step,x,y,z):
        nonlocal critic_ready
        if step%8: return
        for wave in (x,y):
            try:
                with torch.no_grad(): feat=features(wave.detach(),z).cpu()[0]
                raw=wave.detach().cpu().numpy()[0]; target=z.detach().cpu().numpy()[0]
                label=(float(pesq(16000,target,quantize(limit(raw)),'wb'))-1.0)/3.5
                if not math.isfinite(label): continue
                (holdout if (step//8)%5==0 else replay).append((feat,min(1.,max(0.,label))))
            except Exception as e: log('CRITIC LABEL SKIP',type(e).__name__)
        if len(replay)<64: return
        critic.train()
        for _ in range(3):
            batch=random.sample(list(replay),min(48,len(replay))); xx=torch.stack([r[0] for r in batch]).cuda(); yy=torch.tensor([r[1] for r in batch],device='cuda')
            critic_opt.zero_grad(set_to_none=True); err=F.smooth_l1_loss(critic(xx).squeeze(1),yy); err.backward(); critic_opt.step()
        if len(holdout)>=32:
            critic.eval()
            with torch.no_grad(): pred=critic(torch.stack([r[0] for r in holdout]).cuda()).squeeze(1).cpu().numpy()
            truth=np.array([r[1] for r in holdout]); mae=float(np.abs(pred-truth).mean()); corr=float(np.corrcoef(pred,truth)[0,1]) if pred.std()>1e-5 and truth.std()>1e-5 else 0.
            critic_ready=mae<=0.12 and corr>=0.35
            if step%160==0: log(f'CRITIC step={step} MAE={mae:.4f} corr={corr:.3f} enabled={critic_ready}')
    recipes=[('head',2e-6,0.0),('tail',1e-6,0.045),('all',5e-7,0.045),('tail',2e-6,0.0),('all',1e-6,0.025)]
    recipe_id=0; anchor={}
    def configure(index):
        nonlocal opt,anchor
        mode,lr,metric_weight=recipes[index%len(recipes)]
        last=max(0,len(model.blocks)-2)
        for name,p in model.named_parameters():
            train=mode=='all' or name.startswith('deconv.') or (mode=='tail' and name.startswith('blocks.') and int(name.split('.')[1])>=last)
            p.requires_grad_(train)
        params=[p for p in model.parameters() if p.requires_grad]
        if not params: raise RuntimeError('No trainable model parameters')
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=1e-5)
        anchor={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        log('RECIPE',index,mode,'lr',lr,'metric_weight',metric_weight,'trainable',sum(p.numel() for p in params))
    def training_mode():
        model.train()
        for module in [model.conv,*model.blocks,model.deconv]:
            if not any(p.requires_grad for p in module.parameters()): module.eval()
    def objective(y,z):
        scale=z.square().mean(-1,keepdim=True).clamp_min(1e-6).sqrt(); yn=y/scale; zn=z/scale
        loss=0.45*F.l1_loss(yn,zn)
        for n,w in wins.items():
            a=torch.stft(yn,n,n//4,n,window=w,return_complex=True); b=torch.stft(zn,n,n//4,n,window=w,return_complex=True)
            aa=(a.abs()+1e-6).pow(0.3); bb=(b.abs()+1e-6).pow(0.3)
            ac=a/(a.abs()+1e-6).pow(0.7); bc=b/(b.abs()+1e-6).pow(0.7)
            loss=loss+0.15*F.l1_loss(aa,bb)+0.075*(ac-bc).abs().mean()
        # Speech preservation and a small weight anchor prevent excessive drift.
        loss=loss+0.02*torch.abs(torch.log((yn.square().mean(-1)+1e-6)/(zn.square().mean(-1)+1e-6))).mean()
        penalty=sum((p-anchor[n]).square().mean()/(anchor[n].square().mean()+1e-6) for n,p in model.named_parameters() if n in anchor)/len(anchor)
        loss=loss+0.02*penalty
        if critic_ready and recipes[recipe_id%len(recipes)][2]>0:
            critic.eval()
            for p in critic.parameters(): p.requires_grad_(False)
            loss=loss+recipes[recipe_id%len(recipes)][2]*(1-critic(features(y,z)).mean())
            for p in critic.parameters(): p.requires_grad_(True)
        return loss
    def evaluate(step):
        model.eval(); rows=[]
        for i,(key,x,z) in enumerate(validation):
            p,s=metrics(z,tf.enhance(x)); rows.append((key,p,s))
            if (i+1)%40==0: log('Val',i+1,'/164')
        score=float(np.mean([r[1] for r in rows])); snr=float(np.mean([r[2] for r in rows]))
        with (OUT/'validation.csv').open('a',newline='') as f:
            w=csv.writer(f)
            if f.tell()==0: w.writerow(['step','pesq_wb','snr_db','n'])
            w.writerow([step,score,snr,len(rows)])
        with (OUT/'validation_per_file_latest.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['file','pesq','snr']); w.writerows(rows)
        log(f'VALIDATION step={step} PESQ={score:.6f} SNR={snr:.4f} n={len(rows)}')
        return score,snr
    def cpu_state(): return {k:v.detach().cpu() for k,v in model.state_dict().items()}
    def save_candidate(path,step,p,s):
        data=dict(payload); data.update(model=cpu_state(),external_steps=step,val_pesq_wb=p,val_snr_db=s)
        atomic_torch(path,data)
    BEST=OUT/'best_tf_external_v2.pt'
    step=0; best=-math.inf; best_snr=None; best_step=0; last_eval=-1; stale=0
    # Resume ONLY the globally best evaluated weights; never inherit a degraded optimizer.
    resumes=[p for p in mount.rglob('best_tf_external_v2.pt') if p.is_file()]
    if len(resumes)>1 or (EXPECT_RESUME and len(resumes)!=1): raise RuntimeError('Expected exactly one prior V2 best checkpoint')
    if resumes:
        previous=resumes[0].parent; state=torch.load(resumes[0],map_location='cpu',weights_only=True)
        if state.get('source_commit')!=REF: raise RuntimeError('Source checkpoint mismatch')
        model.load_state_dict(state['model'],strict=True)
        for name in ('best_tf_external_v2.pt','validation.csv','winner.json','training.csv'):
            if (previous/name).exists(): shutil.copy2(previous/name,OUT/name)
        progress=json.loads((previous/'progress.json').read_text()); step=int(progress['total_steps']); recipe_id=int(progress['recipe_id'])+1
        best=float(state['val_pesq_wb']); best_snr=float(state['val_snr_db']); best_step=int(state['external_steps'])
        log('RESUME BEST',best_step,best,'global step',step)
    def record():
        atomic_json(OUT/'winner.json',dict(step=best_step,pesq=best,snr=best_snr,n=164,checkpoint=BEST.name,external_only_training=True))
        atomic_json(OUT/'progress.json',dict(total_steps=step,recipe_id=recipe_id,best_step=best_step,best_pesq=best))
    def save_best(p,s):
        data=dict(payload); data.update(model=cpu_state(),external_steps=step,val_pesq_wb=p,val_snr_db=s,source_commit=REF)
        atomic_torch(BEST,data)
    def check():
        nonlocal best,best_snr,best_step,last_eval,stale,recipe_id
        p,s=evaluate(step); last_eval=step
        if p>best+1e-6:
            best,best_snr,best_step=p,s,step; stale=0; save_best(p,s)
        else:
            stale+=1
            # Two unsuccessful evaluations, or one severe drop: restore best and change trainable layers/loss/LR.
            if stale>=2 or p<best-0.025:
                state=torch.load(BEST,map_location='cpu',weights_only=True)
                model.load_state_dict(state['model'],strict=True); recipe_id+=1; stale=0; configure(recipe_id)
                log('ROLLBACK',step,'to',best_step,best,'new recipe',recipe_id)
        record(); training_mode()
    if not resumes:
        if time.monotonic()>DEADLINE-300: raise RuntimeError('Too little time for baseline')
        check()
    else:
        # Recheck inherited model to catch mismatched evaluation environment.
        p,s=evaluate(step); last_eval=step
        if abs(p-best)>0.005: raise RuntimeError(f'Inherited best not reproduced: {p} vs {best}')
        record()
    configure(recipe_id); training_mode(); losses=[]; initial_step=step
    while time.monotonic()<DEADLINE-330:
        x,z=sample(step+1,0); x=torch.as_tensor(x[None,:],device='cuda'); z=torch.as_tensor(z[None,:],device='cuda')
        opt.zero_grad(set_to_none=True); y=forward(x); loss=objective(y,z)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss; best preserved')
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0,error_if_nonfinite=True); opt.step()
        step+=1; losses.append(float(loss.detach())); learn_critic(step,x,y,z)
        if step%32==0:
            avg=float(np.mean(losses)); losses=[]; log(f'EXTERNAL V2 step={step} loss={avg:.6f} recipe={recipe_id} best={best:.6f}')
            with (OUT/'training.csv').open('a',newline='') as f:
                w=csv.writer(f)
                if f.tell()==0: w.writerow(['step','loss','recipe','lr','critic_enabled'])
                w.writerow([step,avg,recipe_id,opt.param_groups[0]['lr'],critic_ready])
        if step%SAVE_EVERY==0: record()
        if step%EVAL_EVERY==0 and time.monotonic()<DEADLINE-300: check()
    if step>last_eval and time.monotonic()<DEADLINE-210: check()
    record(); log('FINISHED',json.dumps(dict(steps_this_run=step-initial_step,total_steps=step,best_step=best_step,best_pesq=best,best_snr=best_snr)))

if __name__=='__main__':
    if '--self-test' in sys.argv: self_test()
    else: main()
