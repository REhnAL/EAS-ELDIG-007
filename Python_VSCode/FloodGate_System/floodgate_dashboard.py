import time, threading, csv, math
from pathlib import Path
from datetime import datetime
from collections import deque, Counter
import tkinter as tk
from tkinter import ttk, messagebox
import cv2, numpy as np, pandas as pd, joblib, serial
from serial.tools import list_ports
from PIL import Image, ImageTk

BASE=Path(__file__).resolve().parent
FEATURES=['detected','center_x','center_y','area','circularity','aspect_ratio','hue','saturation','value']
FIELDS=['stm_ms','distance_raw','adc','U','H','L','Q','servo_command_deg','led_command','buzzer_command']
CLASSES={0:'DOWN',1:'UP',2:'NO_OBJECT',3:'TRANSITION'}
BG='#0b1220'; PANEL='#131f32'; FG='#e6edf7'; MUTED='#8fa6c2'; BLUE='#60a5fa'; GREEN='#34d399'; RED='#fb7185'; YELLOW='#fbbf24'

def extract(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,np.array([95,70,25]),np.array([135,255,255]))
    k=np.ones((5,5),np.uint8)
    mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_OPEN,k),cv2.MORPH_CLOSE,k)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    f=[0,-1,-1,0.,0.,0.,0.,0.,0.]
    if contours:
        c=max(contours,key=cv2.contourArea); a=cv2.contourArea(c); p=cv2.arcLength(c,True)
        if a>500 and p>0:
            x,y,w,h=cv2.boundingRect(c); m=cv2.moments(c)
            cx,cy=(int(m['m10']/m['m00']),int(m['m01']/m['m00'])) if m['m00'] else (x+w//2,y+h//2)
            obj=np.zeros_like(mask); cv2.drawContours(obj,[c],-1,255,-1)
            h1,s,v,_=cv2.mean(hsv,mask=cv2.bitwise_and(obj,mask))
            f=[1,cx,cy,round(a,3),round(4*math.pi*a/p**2,5),round(w/h,5),round(h1,3),round(s,3),round(v,3)]
            cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2); cv2.circle(frame,(cx,cy),5,(0,0,255),-1)
    for x in (370,400,430): cv2.line(frame,(x,0),(x,599),(0,220,255),1)
    cv2.putText(frame,'UP',(20,575),0,1,(0,255,0),2); cv2.putText(frame,'DOWN',(650,575),0,1,(255,180,0),2)
    return f,mask

class App:
    def __init__(self,root):
        self.root=root; root.title('FLOODGATE | Intelligent Monitoring'); root.geometry('1280x820'); root.minsize(1000,700); root.configure(bg=BG)
        self.stop=threading.Event(); self.lock=threading.Lock(); self.packet=None; self.received=0; self.cam=None; self.error='Disconnected'; self.camera_error='Disconnected'; self.workers=[]; self.log=None; self.count=Counter(); self.history=deque(maxlen=240); self.lastlog=0; self.starttime=0; self.laststatus=None
        self.port=tk.StringVar(value='COM8'); self.index=tk.StringVar(value='1'); self.mask=tk.BooleanVar(value=False)
        style=ttk.Style(); style.theme_use('clam'); style.configure('TCombobox',fieldbackground=PANEL,background=PANEL,foreground=FG); style.configure('TNotebook',background=BG,borderwidth=0); style.configure('TNotebook.Tab',background=PANEL,foreground=FG,padding=(18,9)); style.map('TNotebook.Tab',background=[('selected','#25446b')]);
        top=tk.Frame(root,bg=BG); top.pack(fill='x',padx=22,pady=(16,8)); self.label(top,'FLOODGATE / CONTROL CENTER',23,BLUE,True).pack(side='left'); self.live=self.label(top,'● OFFLINE',12,MUTED,True); self.live.pack(side='right')
        bar=tk.Frame(root,bg=PANEL); bar.pack(fill='x',padx=22,pady=5)
        self.label(bar,'STM32',11,MUTED).pack(side='left',padx=10); self.combo=ttk.Combobox(bar,textvariable=self.port,width=9); self.combo.pack(side='left'); self.label(bar,'Camera',11,MUTED).pack(side='left',padx=10); tk.Entry(bar,textvariable=self.index,width=4,bg=BG,fg=FG,insertbackground=FG).pack(side='left')
        for name,fn in [('Refresh',self.refresh),('Connect',self.connect),('Disconnect',self.disconnect)]: tk.Button(bar,text=name,command=fn,bg='#24466b',fg=FG,relief='flat',padx=12,pady=6).pack(side='left',padx=5,pady=8)
        self.info=self.label(bar,'115200 baud • Read-only',10,MUTED); self.info.pack(side='right',padx=12)
        nb=ttk.Notebook(root); nb.pack(fill='both',expand=True,padx=22,pady=8); overview=tk.Frame(nb,bg=BG); analytics=tk.Frame(nb,bg=BG); nb.add(overview,text='Live overview'); nb.add(analytics,text='Signals & diagnostics')
        cards=tk.Frame(overview,bg=BG); cards.pack(fill='x'); self.values={}
        for i,(key,title) in enumerate([('distance','US100 / distance'),('adc','Water level / ADC'),('float','Float switch / L'),('gate','Gate command / Q')]):
            cards.columnconfigure(i,weight=1); c=tk.Frame(cards,bg=PANEL); c.grid(row=0,column=i,sticky='nsew',padx=4,pady=4); self.label(c,title,11,MUTED).pack(anchor='w',padx=12,pady=(10,0)); self.values[key]=self.label(c,'—',24,FG,True); self.values[key].pack(anchor='w',padx=12,pady=(0,12))
        body=tk.Frame(overview,bg=BG); body.pack(fill='both',expand=True); body.columnconfigure(0,weight=3); body.columnconfigure(1,weight=2); body.rowconfigure(0,weight=1)
        left=tk.Frame(body,bg=PANEL); left.grid(row=0,column=0,sticky='nsew',padx=4,pady=4); self.label(left,'01 / LIVE CAMERA',12,BLUE,True).pack(anchor='w',padx=12,pady=8); tk.Checkbutton(left,text='HSV mask',variable=self.mask,bg=PANEL,fg=FG,selectcolor=BG,activebackground=PANEL,activeforeground=FG).pack(anchor='w',padx=12); self.video=self.label(left,'Connect to DroidCam',14,MUTED); self.video.pack(fill='both',expand=True,padx=8,pady=8)
        right=tk.Frame(body,bg=PANEL); right.grid(row=0,column=1,sticky='nsew',padx=4,pady=4); self.label(right,'02 / SENSOR VERIFICATION',12,BLUE,True).pack(anchor='w',padx=12,pady=10); self.status=self.label(right,'OFFLINE',19,YELLOW,True); self.status.pack(anchor='w',padx=12); self.details=self.label(right,'Awaiting data',12,FG); self.details.configure(justify='left',wraplength=390); self.details.pack(anchor='w',padx=12,pady=12); self.label(right,'03 / FSM & ACTUATORS',12,BLUE,True).pack(anchor='w',padx=12,pady=6); self.fsm=self.label(right,'Q(next) = L · (U + H + Q)',13,FG); self.fsm.configure(justify='left'); self.fsm.pack(anchor='w',padx=12,pady=8); self.label(right,'04 / SESSION LOG',12,BLUE,True).pack(anchor='w',padx=12,pady=6); self.stats=self.label(right,'No samples',11,MUTED); self.stats.configure(justify='left'); self.stats.pack(anchor='w',padx=12,pady=5)
        self.graph=tk.Canvas(analytics,bg=PANEL,highlightthickness=0,height=350); self.graph.pack(fill='both',expand=True,pady=5); self.diag=self.label(analytics,'Awaiting data',12,FG); self.diag.configure(justify='left'); self.diag.pack(anchor='w',pady=8); self.footer=self.label(root,'Offline • No hardware commands are transmitted',10,MUTED); self.footer.pack(anchor='w',padx=24,pady=(0,8)); self.refresh(); root.protocol('WM_DELETE_WINDOW',self.close); root.after(80,self.tick)
    def label(self,parent,text,size,color,bold=False): return tk.Label(parent,text=text,font=('Segoe UI',size,'bold' if bold else 'normal'),fg=color,bg=parent.cget('bg'),anchor='w')
    def refresh(self): self.combo['values']=[p.device for p in list_ports.comports()]
    def connect(self):
        if any(w.is_alive() for w in self.workers): return
        try: idx=int(self.index.get()); model=joblib.load(BASE/'nn_results'/'floodgate_nn.joblib'); folder=BASE/'dashboard_results'; folder.mkdir(exist_ok=True); path=folder/f'dashboard_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'; self.log=open(path,'w',newline='',encoding='utf8'); self.writer=csv.writer(self.log); self.writer.writerow(['timestamp',*FIELDS,'serial_valid','serial_age_ms',*FEATURES,'nn_state','confidence','inference_ms','fps','verification']); self.log.flush()
        except Exception as e: messagebox.showerror('Connection setup',str(e)); return
        self.stop.clear(); self.packet=None; self.cam=None; self.error='Connecting'; self.camera_error='Connecting'; self.count.clear(); self.history.clear(); self.starttime=time.monotonic(); self.lastlog=0; self.footer.config(text=str(path)); port=self.port.get(); self.workers=[threading.Thread(target=self.serial_worker,args=(port,),daemon=True),threading.Thread(target=self.camera_worker,args=(idx,model),daemon=True)]; [w.start() for w in self.workers]
    def serial_worker(self,port):
        try:
            with serial.Serial(port,115200,timeout=.1) as s:
                buf=b''
                while not self.stop.is_set():
                    buf+=s.read(s.in_waiting or 1)
                    while b'\n' in buf:
                        line,buf=buf.split(b'\n',1)
                        try:
                            v=list(map(int,line.decode('ascii').strip().split(',')))
                            if len(v)!=10 or any(x not in (0,1) for x in v[3:7]+v[8:10]): continue
                        except (ValueError,UnicodeError): continue
                        with self.lock: self.packet=dict(zip(FIELDS,v)); self.received=time.monotonic(); self.error=''
                    if len(buf)>4096: buf=b''
        except Exception as e:
            with self.lock: self.packet=None; self.error=str(e)
    def camera_worker(self,idx,model):
        cap=None
        try:
            for backend in (cv2.CAP_DSHOW,cv2.CAP_MSMF):
                c=cv2.VideoCapture(idx,backend); ok,frame=c.read() if c.isOpened() else (False,None)
                if ok: cap=c; break
                c.release()
            if cap is None: raise RuntimeError('DroidCam unavailable')
            prev=time.monotonic()
            while not self.stop.is_set():
                ok,frame=cap.read()
                if not ok: raise RuntimeError('Camera frame unavailable')
                frame=cv2.resize(frame,(800,600)); f,mask=extract(frame); t=time.perf_counter(); p=model.predict_proba(pd.DataFrame([f],columns=FEATURES))[0]; i=int(np.argmax(p)); state=CLASSES[int(model.classes_[i])]; ms=(time.perf_counter()-t)*1000; now=time.monotonic(); fps=1/max(now-prev,.000001); prev=now
                with self.lock: self.cam=(frame,mask,f,state,float(p[i]),ms,fps,now); self.camera_error=''
        except Exception as e:
            with self.lock: self.cam=None; self.camera_error=str(e)
        finally:
            if cap is not None: cap.release()
    def disconnect(self):
        self.stop.set(); self.packet=None; self.cam=None
        if self.log: self.log.close(); self.log=None
    def close(self): self.disconnect(); self.root.destroy()
    def tick(self):
        now=time.monotonic()
        with self.lock: p=self.packet; age=now-self.received; c=self.cam; err=self.error; ce=self.camera_error
        active=self.log is not None; valid=active and p is not None and age<=.75; cv=active and c is not None and now-c[7]<=1
        f,state,conf,ms,fps=(c[2:7] if cv else (['']*9,'CAMERA_ERROR',None,None,None)); fl=('UP' if p['L'] else 'DOWN') if valid else 'UNKNOWN'
        status='OFFLINE' if not active else 'SERIAL UNAVAILABLE' if not valid else 'CAMERA UNVERIFIED' if not cv or state=='NO_OBJECT' or not f[0] else 'WAITING VERIFICATION' if state=='TRANSITION' else 'VERIFIED '+fl if state==fl else 'MISMATCH'
        color=GREEN if status.startswith('VERIFIED') else RED if status=='MISMATCH' else YELLOW; self.status.config(text=status,fg=color); self.live.config(text='● LIVE' if valid and cv else '● DEGRADED' if active else '● OFFLINE',fg=GREEN if valid and cv else YELLOW)
        for k,v in {'distance':f"{p['distance_raw']/100:.2f} cm" if valid and p['distance_raw']>=0 else '—','adc':str(p['adc']) if valid else '—','float':fl,'gate':('OPEN' if p['Q'] else 'CLOSED') if valid else '—'}.items(): self.values[k].config(text=v)
        self.details.config(text=f'Float switch: {fl}\nCamera NN: {state if cv else "UNAVAILABLE"}\n'+(f'Model confidence: {conf:.2%}\nInference: {ms:.2f} ms  |  FPS: {fps:.1f}' if cv else ce[:160]))
        self.fsm.config(text='Q(next) = L · (U + H + Q)\n'+(f"UHL: {p['U']}{p['H']}{p['L']}   |   Q: {p['Q']}\nServo command: {p['servo_command_deg']}°\nLED: {p['led_command']}   |   Buzzer: {p['buzzer_command']}" if valid else 'STM32 data unavailable'))
        if cv:
            img=Image.fromarray(c[1] if self.mask.get() else cv2.cvtColor(c[0],cv2.COLOR_BGR2RGB)); img.thumbnail((max(100,self.video.winfo_width()-8),max(100,self.video.winfo_height()-8))); self.photo=ImageTk.PhotoImage(img); self.video.config(image=self.photo,text='')
        else: self.video.config(image='',text='Camera unavailable' if active else 'Connect to DroidCam')
        if active and now-self.lastlog>=.1:
            self.lastlog=now; self.count[status]+=1; self.history.append((now,p['distance_raw']/100 if valid and p['distance_raw']>=0 else None,p['adc'] if valid else None,conf)); self.writer.writerow([datetime.now().isoformat(timespec='milliseconds'),*[p[k] if valid else '' for k in FIELDS],int(valid),round(age*1000,2) if p else '',*f,state,conf,ms,fps,status]); self.log.flush()
        self.stats.config(text=f'Samples: {sum(self.count.values())}  |  Verified: {self.count["VERIFIED UP"]+self.count["VERIFIED DOWN"]}\nMismatch: {self.count["MISMATCH"]}  |  Waiting: {self.count["WAITING VERIFICATION"]}\nCamera unverified: {self.count["CAMERA UNVERIFIED"]}\nSerial unavailable: {self.count["SERIAL UNAVAILABLE"]}')
        self.diag.config(text=f'Serial: {"valid" if valid else err or "stale"}  |  Age: {age*1000:.0f} ms' if p else f'Serial: {err}\nCamera: {ce or "available"}'); self.draw(); self.root.after(80,self.tick)
    def draw(self):
        g=self.graph; g.delete('all'); w=max(g.winfo_width(),300); h=max(g.winfo_height(),300); data=list(self.history); band=h/3
        for j,(name,scale,col) in enumerate([('US100 / cm',100,BLUE),('Water ADC / counts',4095,GREEN),('NN confidence / %',1,YELLOW)]):
            y=j*band; g.create_text(15,y+14,text=name,anchor='w',fill=FG,font=('Segoe UI',11,'bold')); vals=[r[j+1] for r in data]; scale=max([scale]+[v for v in vals if v is not None]); g.create_text(w-12,y+14,text=f'0 – {scale:g}' if j!=2 else '0 – 100%',anchor='e',fill=MUTED); g.create_line(12,y+band-10,w-12,y+band-10,fill=MUTED); prev=None
            for i,v in enumerate(vals):
                if v is None: prev=None; continue
                pt=(12+(w-24)*i/max(1,len(vals)-1),y+band-10-(band-38)*v/scale)
                if prev: g.create_line(*prev,*pt,fill=col,width=2)
                prev=pt

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
