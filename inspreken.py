# Spreekt teksten/<taal>.json in met Supertonic 3 via sherpa-onnx en maakt er een pakket van: alle fragmenten achter elkaar, plus een lijst met lengtes.
# python inspreken.py MODELMAP WHISPERMAP STEM TAAL UITMAP
# Elk fragment wordt teruggeluisterd met spraakherkenning. Klopt het slecht, dan spreekt hij het opnieuw in en blijft de beste over.
import sherpa_onnx as so, soundfile as sf, numpy as np, subprocess, sys, json, os, struct, difflib, re, unicodedata, time
d,w,naam,taal,uit=sys.argv[1:]; os.makedirs(uit,exist_ok=True)
# f1=F5, f2=F3, m1=M5, m2=half M5 half M2
b=open(d+'/voice.bin','rb').read(); h=struct.unpack('<6q',b[:48]); n1=int(np.prod(h[:3])); A=np.frombuffer(b[48:48+n1*4],'<f4').reshape(h[:3]); C=np.frombuffer(b[48+n1*4:],'<f4').reshape(h[3:]); mix=lambda X:np.concatenate([X,((X[9]+X[6])/2)[None]]).astype('<f4').tobytes()
open('stijl.bin','wb').write(struct.pack('<6q',h[0]+1,*h[1:3],h[3]+1,*h[4:])+mix(A)+mix(C)); sid={'f1':4,'f2':2,'m1':9,'m2':10}[naam]
m=so.OfflineTtsSupertonicModelConfig(**{k:f'{d}/{k}.int8.onnx' for k in ('duration_predictor','text_encoder','vector_estimator','vocoder')},tts_json=d+'/tts.json',unicode_indexer=d+'/unicode_indexer.bin',voice_style='stijl.bin')
t=so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(supertonic=m,num_threads=4,provider='cpu')))
r=so.OfflineRecognizer.from_whisper(encoder=w+'/small-encoder.int8.onnx',decoder=w+'/small-decoder.int8.onnx',tokens=w+'/small-tokens.txt',language=taal,num_threads=4)
# Losse korte woorden klinken beter in een klein zinnetje
ZEG={'Adem in':'En adem in.','Adem uit':'En adem uit.','Houd vast':'En houd vast.','Breathe in':'And breathe in.','Breathe out':'And breathe out.','Hold':'And hold.','Inspira':'E inspira.' if taal=='pt' else 'Y ahora inspira.','Espira':'Y espira.','Mantén':'Y mantén.','Inspire':'E inspire.','Expire':'E expire.','Segure':'E segure.'}
def spreek(z):
    g=so.GenerationConfig(); g.sid=sid; g.num_steps=12; g.speed=.82; g.extra['lang']=taal; a=t.generate(z,g); x=np.array(a.samples); sr=a.sample_rate; k=np.where(np.abs(x)>.008)[0]; x=x[max(0,k[0]-int(.05*sr)):k[-1]+int(.15*sr)]; n=int(.02*sr); x[:n]*=np.linspace(0,1,n); x[-n:]*=np.linspace(1,0,n); e=np.sqrt(np.convolve(x**2,np.ones(sr//5)/(sr//5),'same')); return np.clip(x*.14/np.percentile(e,85),-.95,.95),sr
kaal=lambda s:re.sub(r'[^a-z0-9]','',unicodedata.normalize('NFD',s.lower()))
def hoor(x,sr):
    y=np.interp(np.arange(0,len(x)/sr,1/16000),np.arange(len(x))/sr,np.convolve(x,np.ones(3)/3,'same')).astype(np.float32); s=r.create_stream(); s.accept_waveform(16000,np.concatenate([np.zeros(4800,np.float32),y,np.zeros(8000,np.float32)])); r.decode_stream(s); return s.result.text
L=sorted(json.load(open(f'teksten/{taal}.json'))); pak=b''; lens=[]; slecht=[]; b0=time.time(); duur=0
for i,(k,tx) in enumerate(L):
    z=ZEG.get(tx,tx); z=z if z[-1] in '.?!' else z+'.'; best=None
    for _ in range(4):
        x,sr=spreek(z); h_=hoor(x,sr); p=difflib.SequenceMatcher(None,kaal(z),kaal(h_),autojunk=False).ratio()
        if not best or p>best[0]: best=(p,x,h_)
        if p>.86: break
    p,x,h_=best; sf.write('_.wav',x,sr); o=subprocess.run(['ffmpeg','-loglevel','error','-i','_.wav','-ac','1','-c:a','libopus','-b:a','20k','-frame_duration','60','-map_metadata','-1','-f','ogg','-'],capture_output=True,check=True).stdout; pak+=o; lens.append(len(o)); duur+=len(x)/sr
    if p<.75: slecht.append((round(p,2),tx,h_))
    if i%50==0: print(i,len(L),round(time.time()-b0),'s',flush=True)
open(f'{uit}/{naam}-{taal}.bin','wb').write(pak); json.dump({'k':[k for k,_ in L],'n':lens},open(f'{uit}/{naam}-{taal}.json','w'),separators=(',',':'))
print(naam,taal,len(L),'zinnen',round(duur),'s spraak',len(pak)//1024,'KB; twijfel',len(slecht))
for s in sorted(slecht): print('?',*s,sep=' | ')
