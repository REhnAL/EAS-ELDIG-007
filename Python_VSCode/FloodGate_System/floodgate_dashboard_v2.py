"""Floodgate V2 — desktop monitoring. No actuator writes."""
import sys, csv, time, math, threading, json, shutil
from pathlib import Path
from datetime import datetime
from collections import deque, Counter
import cv2, numpy as np, pandas as pd, joblib, serial
from serial.tools import list_ports
from PySide6.QtCore import Qt, QTimer, QRectF, QPointF
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont, QImage, QPixmap, QPainterPath
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QFrame,QLabel,QPushButton,QComboBox,QSpinBox,
    QVBoxLayout,QHBoxLayout,QGridLayout,QStackedWidget,QScrollArea,QTableWidget,QTableWidgetItem,
    QHeaderView,QFileDialog,QMessageBox,QCheckBox,QSizePolicy,QProgressBar,QGroupBox)

BASE=Path(__file__).resolve().parent
FEATURES=['detected','center_x','center_y','area','circularity','aspect_ratio','hue','saturation','value']
FIELDS=['stm_ms','distance_raw','adc','U','H','L','Q','servo_command_deg','led_command','buzzer_command']
CLASSES={0:'DOWN',1:'UP',2:'NO_OBJECT',3:'TRANSITION'}
STATUSES=['VERIFIED UP','VERIFIED DOWN','MISMATCH','WAITING VERIFICATION','CAMERA UNVERIFIED','SERIAL UNAVAILABLE']
BG='#0a101c'; PANEL='#111d2e'; EDGE='#26374c'; FG='#e9f0fb'; MUTED='#92a9c4'; BLUE='#63adff'; GREEN='#39d9ac'; RED='#ff758e'; YELLOW='#ffd166'
COLORS={'VERIFIED UP':GREEN,'VERIFIED DOWN':GREEN,'MISMATCH':RED,'WAITING VERIFICATION':YELLOW,'CAMERA UNVERIFIED':YELLOW,'SERIAL UNAVAILABLE':RED,'OFFLINE':MUTED}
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


def rule(f):
    return 'NO_OBJECT' if not f[0] else 'UP' if f[1]<370 else 'DOWN' if f[1]>430 else 'TRANSITION'

def verification(p, f, state):
    if p is None: return 'SERIAL UNAVAILABLE'
    if not f or not f[0] or state in ('NO_OBJECT','CAMERA_ERROR'): return 'CAMERA UNVERIFIED'
    if state=='TRANSITION': return 'WAITING VERIFICATION'
    return 'VERIFIED '+state if state==('UP' if p['L'] else 'DOWN') else 'MISMATCH'

def parse_packet(line):
    v=list(map(int,line.decode('ascii').strip().split(',')))
    if len(v)!=10 or any(x not in (0,1) for x in v[3:7]+v[8:10]): raise ValueError('invalid packet')
    return dict(zip(FIELDS,v))

def label(s='',kind=''):
    l=QLabel(s); l.setProperty('kind',kind); l.setWordWrap(True); return l

def set_color(l,s,c):
    l.setText(str(s)); l.setStyleSheet('color:'+c+';')

def panel(title=None):
    w=QFrame(); w.setObjectName('panel'); v=QVBoxLayout(w); v.setContentsMargins(16,13,16,13); v.setSpacing(9)
    if title: v.addWidget(label(title,'section'))
    return w,v

def button(s,fn,primary=False):
    b=QPushButton(s); b.clicked.connect(fn)
    if primary: b.setObjectName('primary')
    return b

def table(headers):
    t=QTableWidget(0,len(headers)); t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().hide(); t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.setAlternatingRowColors(True); return t

def fill_table(t,rows):
    t.setRowCount(len(rows))
    for i,row in enumerate(rows):
        for j,val in enumerate(row): t.setItem(i,j,QTableWidgetItem(str(val)))

class Video(QWidget):
    def __init__(self,title):
        super().__init__(); self.image=None; self.proxy=None; self.title=title; self.note='No camera frame'; self.setMinimumSize(240,165)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
    def put(self,frame,note='No camera frame',proxy=None):
        self.note=note; self.proxy=proxy
        if frame is None: self.image=None
        else:
            if frame.ndim==2: a=np.ascontiguousarray(frame); fmt=QImage.Format.Format_Grayscale8
            else: a=np.ascontiguousarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); fmt=QImage.Format.Format_RGB888
            self.image=QImage(a.data,a.shape[1],a.shape[0],a.strides[0],fmt).copy()
        self.update()
    def paintEvent(self,event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#080e18'))
        if self.image:
            pix=QPixmap.fromImage(self.image).scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((self.width()-pix.width())//2,(self.height()-pix.height())//2,pix)
        elif self.proxy is not None:
            # Only a schematic centroid, never reconstructed pixels or mask.
            f=self.proxy; scale=min(self.width()/800,self.height()/600)
            p.translate((self.width()-800*scale)/2,(self.height()-600*scale)/2); p.scale(scale,scale)
            for x,w,c in [(0,370,'#10342f'),(370,60,'#393322'),(430,370,'#152d49')]:
                p.fillRect(QRectF(x,0,w,600),QColor(c))
            p.setPen(QPen(QColor(YELLOW),2,Qt.PenStyle.DashLine)); p.drawLine(400,0,400,600)
            p.setFont(QFont('Segoe UI',20)); p.setPen(QColor(GREEN)); p.drawText(QRectF(0,10,370,40),Qt.AlignmentFlag.AlignCenter,'UP')
            p.setPen(QColor(BLUE)); p.drawText(QRectF(430,10,370,40),Qt.AlignmentFlag.AlignCenter,'DOWN')
            if f[0]:
                x,y=f[1],f[2]; p.setBrush(QColor(BLUE)); p.setPen(QPen(QColor(FG),3)); p.drawEllipse(QPointF(x,y),13,13)
                p.drawLine(QPointF(x-25,y),QPointF(x+25,y)); p.drawLine(QPointF(x,y-25),QPointF(x,y+25))
                p.setFont(QFont('Segoe UI',16)); p.drawText(QRectF(0,490,800,40),Qt.AlignmentFlag.AlignCenter,f'Centroid: X={x:.0f}, Y={y:.0f} px')
            else:
                p.setPen(QColor(MUTED)); p.drawText(QRectF(0,220,800,80),Qt.AlignmentFlag.AlignCenter,'NO OBJECT')
            p.fillRect(QRectF(0,550,800,50),QColor('#0a101c')); p.setPen(QColor(MUTED)); p.setFont(QFont('Segoe UI',16)); p.drawText(QRectF(0,550,800,50),Qt.AlignmentFlag.AlignCenter,'REPLAY • recorded centroid schematic, not video')
        else:
            p.setPen(QColor(MUTED)); p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,self.note)

class Plot(QWidget):
    def __init__(self,title,series,unit='',digital=False):
        super().__init__(); self.title=title; self.series=series; self.unit=unit; self.digital=digital; self.data=[]; self.window=30; self.auto=True; self.iterations=False; self.setMinimumHeight(185 if not digital else 240)
    def put(self,data,window=30,auto=True):
        self.data=data; self.window=window; self.auto=auto; self.update()
    def paintEvent(self,event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.fillRect(self.rect(),QColor(PANEL))
        w,h=self.width(),self.height(); left,right,top,bottom=65,w-16,36,h-29
        if right<=left or bottom<=top: return
        p.setPen(QColor(FG)); p.setFont(QFont('Segoe UI',11,QFont.Weight.DemiBold)); p.drawText(12,22,self.title)
        end=self.data[-1]['t'] if self.data else 0; start=end-self.window
        data=[r for r in self.data if r['t']>=start]
        p.setFont(QFont('Segoe UI',9))
        for k in range(6):
            x=left+(right-left)*k/5; p.setPen(QPen(QColor(EDGE),1,Qt.PenStyle.DashLine)); p.drawLine(QPointF(x,top),QPointF(x,bottom))
            p.setPen(QColor(MUTED)); p.drawText(QRectF(x-30,bottom+5,60,20),Qt.AlignmentFlag.AlignCenter,f'{start+self.window*k/5:.0f}' if self.iterations else f'{-self.window+self.window*k/5:.0f}s')
        if self.digital:
            band=(bottom-top)/len(self.series)
            for j,(key,c) in enumerate(self.series):
                y=top+j*band; p.setPen(QColor(MUTED)); p.drawText(QRectF(0,y,58,band),Qt.AlignmentFlag.AlignVCenter|Qt.AlignmentFlag.AlignRight,key)
                p.setPen(QPen(QColor(EDGE),1)); p.drawLine(QPointF(left,y+band-5),QPointF(right,y+band-5))
                self.line(p,data,key,c,start,end,left,right,y+4,y+band-5,0,1,True)
        else:
            values=[r.get(key) for key,c in self.series for r in data if r.get(key) is not None]
            if self.series[0][0]=='confidence': lo,hi=0,100
            elif not self.auto: lo,hi=(0,4095) if self.series[0][0]=='adc' else (0,100)
            elif values:
                lo,hi=min(values),max(values); pad=max((hi-lo)*.1,0.000001 if self.iterations else 1); lo=max(0,lo-pad); hi+=pad
            else: lo,hi=0,100
            for k in range(4):
                y=top+(bottom-top)*k/3; val=hi-(hi-lo)*k/3
                p.setPen(QPen(QColor(EDGE),1,Qt.PenStyle.DashLine)); p.drawLine(QPointF(left,y),QPointF(right,y))
                p.setPen(QColor(MUTED)); p.drawText(QRectF(0,y-10,58,20),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f'{val:.3f}' if self.iterations else f'{val:.1f}')
            for key,c in self.series: self.line(p,data,key,c,start,end,left,right,top,bottom,lo,hi,False)
            if values:
                p.setPen(QColor(MUTED)); p.drawText(QRectF(w*.35,5,w*.65-16,22),Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter,f'Min {min(values):.2f}   Avg {sum(values)/len(values):.2f}   Max {max(values):.2f} {self.unit}')
        if not data:
            p.setPen(QColor(MUTED)); p.drawText(QRectF(left,top,right-left,bottom-top),Qt.AlignmentFlag.AlignCenter,'Awaiting samples')
    def line(self,p,data,key,color,start,end,left,right,top,bottom,lo,hi,step):
        p.save(); p.setClipRect(QRectF(left,top,right-left,bottom-top)); p.setPen(QPen(QColor(color),2)); prev=None
        for r in data:
            val=r.get(key)
            if val is None: prev=None; continue
            x=left+(right-left)*(r['t']-start)/max(end-start,.01); y=bottom-(bottom-top)*(val-lo)/max(hi-lo,.001); pt=QPointF(x,y)
            if prev is not None:
                if step: p.drawLine(prev,QPointF(x,prev.y())); p.drawLine(QPointF(x,prev.y()),pt)
                else: p.drawLine(prev,pt)
            else: p.drawPoint(pt)
            prev=pt
        p.restore()

class Twin(QWidget):
    def __init__(self):
        super().__init__(); self.packet=None; self.setMinimumHeight(315)
    def put(self,p): self.packet=p; self.update()
    def paintEvent(self,e):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.fillRect(self.rect(),QColor(PANEL))
        p.scale(self.width()/800,self.height()/345); d=self.packet
        def rect(x,y,w,h,c,edge=None):
            p.setBrush(QColor(c)); p.setPen(QPen(QColor(edge or c),1)); p.drawRoundedRect(QRectF(x,y,w,h),5,5)
        def txt(x,y,w,h,s,c=FG,sz=12):
            p.setPen(QColor(c)); p.setFont(QFont('Segoe UI',sz)); p.drawText(QRectF(x,y,w,h),Qt.AlignmentFlag.AlignCenter,s)
        def line(x,y,x2,y2,c,width=2):
            p.setPen(QPen(QColor(c),width)); p.drawLine(QPointF(x,y),QPointF(x2,y2))
        txt(20,0,760,35,'SCHEMATIC  /  COMMAND STATE — NOT A MEASURED WATER LEVEL',MUTED,11)
        rect(40,92,720,195,'#0b1628',EDGE); rect(45,216,350,65,'#153959'); rect(405,216,350,65,'#153959')
        for yy in (220,235,250,265):
            line(50,yy,390,yy,'#22527b',1); line(410,yy,750,yy,'#22527b',1)
        q=d['Q'] if d else None; l=d['L'] if d else None
        rect(375,43,50,38,'#23507c',BLUE); txt(375,43,50,38,'SERVO',FG,9)
        gatey=85 if q==1 else 102; gateh=95 if q==1 else 180
        rect(385,gatey,30,gateh,'#637b96','#b5c8de')
        for yy in range(gatey+10,gatey+gateh-5,14): line(389,yy,411,yy,'#30465f',1)
        rect(140,65,85,26,'#51667d',MUTED); txt(140,65,85,26,'US100',FG,10)
        for x in (155,182,210): line(x,97,182+(x-182)*2,208,BLUE,1)
        txt(112,34,140,28,('%.2f cm'%(d['distance_raw']/100)) if d and d['distance_raw']>=0 else 'Distance —',BLUE)
        rect(300,130,12,98,'#a8772c',YELLOW); txt(250,95,100,28,'ADC '+str(d['adc']) if d else 'ADC —',YELLOW)
        line(635,85,635,225,MUTED,4); fy=130 if l==1 else 205
        rect(611,fy,48,24,GREEN if l==1 else BLUE if l==0 else '#586579')
        txt(560,44,150,30,'FLOAT '+('UP' if l==1 else 'DOWN' if l==0 else '—'),GREEN if l==1 else MUTED)
        txt(50,290,345,32,'UPSTREAM',MUTED); txt(405,290,345,32,'DOWNSTREAM',MUTED)
        txt(310,310,180,32,'GATE '+('OPEN' if q==1 else 'CLOSED' if q==0 else 'UNKNOWN'),GREEN if q==1 else FG,14)

STYLE="""
QMainWindow,QWidget#root {background:#0a101c;color:#e9f0fb;}
QWidget {color:#e9f0fb;font-family:'Plus Jakarta Sans','Segoe UI';font-size:13px;}
QFrame#panel {background:#111d2e;border:1px solid #26374c;border-radius:12px;}
QFrame#side {background:#0d1726;border-right:1px solid #26374c;}
QFrame#bar {background:#111d2e;border:1px solid #26374c;border-radius:10px;}
QLabel {background:transparent;border:none;}
QLabel[kind="title"] {font-size:25px;font-weight:700;color:#f3f7ff;}
QLabel[kind="subtitle"] {font-size:12px;color:#92a9c4;}
QLabel[kind="section"] {font-size:14px;font-weight:700;color:#b5d8ff;}
QLabel[kind="metric"] {font-size:26px;font-weight:700;color:#edf5ff;}
QLabel[kind="status"] {font-size:22px;font-weight:700;}
QPushButton {background:#1a2b41;border:1px solid #314561;border-radius:7px;padding:8px 13px;font-weight:600;}
QPushButton:hover {background:#284769;border-color:#63adff;}
QPushButton:disabled {color:#65768a;background:#17202e;}
QPushButton#primary {background:#2078d4;border-color:#53aaff;color:white;}
QPushButton#primary:disabled {background:#17202e;color:#65768a;border-color:#26374c;}
QScrollBar:vertical {background:#0a101c;width:11px;margin:0;}
QScrollBar::handle:vertical {background:#36506d;border-radius:5px;min-height:25px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
QPushButton#nav {text-align:left;background:transparent;border:none;padding:12px;}
QPushButton#nav:checked {background:#1b3757;color:#9bd2ff;border-left:3px solid #63adff;}
QComboBox,QSpinBox {background:#0a1525;border:1px solid #344c67;border-radius:6px;padding:6px;min-width:65px;}
QComboBox QAbstractItemView {background:#17283e;selection-background-color:#28547f;}
QScrollArea {border:none;background:transparent;}
QTableWidget {background:#0c1727;alternate-background-color:#152337;gridline-color:#26374c;border:1px solid #26374c;border-radius:6px;}
QHeaderView::section {background:#20334c;color:#b5d8ff;padding:7px;border:0;border-right:1px solid #26374c;}
QProgressBar {border:0;border-radius:4px;background:#22334b;text-align:center;color:#e9f0fb;min-height:8px;max-height:12px;}
QProgressBar::chunk {background:#3fa8f5;border-radius:4px;}
QCheckBox {spacing:7px;}
QMessageBox {background:#111d2e;}
"""

class App(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle('Floodgate • Intelligent Monitoring V2'); self.resize(1400,870); self.setMinimumSize(980,650)
        self.stop=threading.Event(); self.lock=threading.Lock(); self.packet=None; self.cam=None; self.received=0; self.err='Offline'; self.ce='Offline'; self.workers=[]
        self.mode='OFFLINE'; self.log=None; self.path=None; self.count=Counter(); self.history=deque(maxlen=15000); self.recent=deque(maxlen=100); self.lastlog=0; self.start=0
        self.replay=[]; self.replay_times=[]; self.replay_i=0; self.replay_clock=0; self.paused=False
        self.metrics={}; self.nav=[]; self.values={}; self.sub={}; self.pages=[]; self.feature_labels=[]; self.last_render=0
        root=QWidget(); root.setObjectName('root'); self.setCentralWidget(root); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        side=QFrame(); side.setObjectName('side'); side.setFixedWidth(200); sv=QVBoxLayout(side); sv.setContentsMargins(14,22,14,16); sv.setSpacing(7)
        sv.addWidget(label('FLOODGATE','title')); sv.addWidget(label('Intelligent monitoring','subtitle')); sv.addSpacing(22)
        for i,name in enumerate(['Overview','Computer vision','Digital twin','FSM logic','Signal analysis','Neural network','Data logger','System information']):
            b=button(name,lambda _,i=i:self.select(i)); b.setObjectName('nav'); b.setCheckable(True); sv.addWidget(b); self.nav.append(b)
        sv.addStretch(); sv.addWidget(label('STM32  /  OpenCV  /  MLP','subtitle')); sv.addWidget(label('Read-only telemetry','subtitle')); outer.addWidget(side)
        main=QWidget(); ml=QVBoxLayout(main); ml.setContentsMargins(22,16,22,12); ml.setSpacing(12); outer.addWidget(main,1)
        header=QHBoxLayout(); titles=QVBoxLayout(); self.heading=label('Overview','title'); self.desc=label('Live sensor and actuator monitoring','subtitle'); titles.addWidget(self.heading); titles.addWidget(self.desc); header.addLayout(titles,1); self.badge=label('● OFFLINE','section'); header.addWidget(self.badge); ml.addLayout(header)
        bar=QFrame(); bar.setObjectName('bar'); bl=QHBoxLayout(bar); bl.setContentsMargins(10,8,10,8); bl.addWidget(label('Serial')); self.port=QComboBox(); self.port.setEditable(True); self.port.addItem('COM8'); bl.addWidget(self.port); bl.addWidget(label('Camera')); self.idx=QSpinBox(); self.idx.setRange(0,20); self.idx.setValue(1); bl.addWidget(self.idx)
        self.refresh_btn=button('Refresh',self.refresh); bl.addWidget(self.refresh_btn); self.conn=button('Connect',self.connect,True); bl.addWidget(self.conn); self.disc=button('Disconnect',self.disconnect); bl.addWidget(self.disc); bl.addStretch(); self.replay_btn=button('Replay CSV',self.load_replay); bl.addWidget(self.replay_btn); self.pause_btn=button('Pause',self.pause_replay); self.pause_btn.setEnabled(False); bl.addWidget(self.pause_btn); ml.addWidget(bar)
        self.stack=QStackedWidget(); ml.addWidget(self.stack,1); self.footer=label('Offline • Connect hardware or replay a recorded fusion CSV','subtitle'); ml.addWidget(self.footer)
        self.build_overview(); self.build_vision(); self.build_twin(); self.build_fsm(); self.build_signals(); self.build_nn(); self.build_logger(); self.build_info()
        self.select(0); self.refresh(); self.timer=QTimer(self); self.timer.timeout.connect(self.tick); self.timer.start(80)
    def page(self):
        scroll=QScrollArea(); scroll.setWidgetResizable(True); body=QWidget(); body.setObjectName('root'); v=QVBoxLayout(body); v.setContentsMargins(1,1,1,12); v.setSpacing(12); scroll.setWidget(body); self.stack.addWidget(scroll); self.pages.append(v); return v
    def select(self,i):
        self.stack.setCurrentIndex(i)
        for j,b in enumerate(self.nav): b.setChecked(j==i)
        self.heading.setText(self.nav[i].text())
        self.desc.setText(['Live sensor and actuator monitoring','HSV segmentation and real-time inference','Physical system command schematic','Finite-state machine and transition reference','Rolling time-series and digital states','Model architecture and saved training evidence','Session history and CSV export','Hardware mapping and operating limits'][i])
    def metric_card(self,title,key,sub):
        w,v=panel(title); self.values[key]=label('—','metric'); v.addWidget(self.values[key]); self.sub[key]=label(sub,'subtitle'); v.addWidget(self.sub[key]); return w
    def build_overview(self):
        v=self.page(); grid=QGridLayout()
        for i,(title,key,sub) in enumerate([('Ultrasonic distance','distance','US100 · threshold 15 cm'),('Water level','adc','ADC · threshold 800'),('Float switch','float','PA2 · L'),('Gate command','gate','FSM · Q')]): grid.addWidget(self.metric_card(title,key,sub),0,i)
        v.addLayout(grid)
        h=QHBoxLayout(); w,a=panel('Live vision'); self.over_video=Video('Camera'); self.over_video.setMinimumHeight(275); a.addWidget(self.over_video,1); self.over_cam=label('Camera offline','subtitle'); a.addWidget(self.over_cam); h.addWidget(w,3)
        w,b=panel('Cross verification'); self.over_status=label('OFFLINE','status'); b.addWidget(self.over_status); self.over_detail=label('No active session'); b.addWidget(self.over_detail); b.addSpacing(8); b.addWidget(label('Actuator commands','section')); self.over_act=label('Servo —   LED —   Buzzer —'); b.addWidget(self.over_act); b.addStretch(); b.addWidget(label('Session samples','section')); self.over_count=label('0','metric'); b.addWidget(self.over_count); h.addWidget(w,2); v.addLayout(h,1)
        w,a=panel('Communication health'); self.health=label('STM32 offline • Vision offline'); a.addWidget(self.health); v.addWidget(w)
    def build_vision(self):
        v=self.page(); row=QHBoxLayout()
        for name,attr in [('Camera feed','vision_video'),('HSV segmentation','mask_video')]:
            w,a=panel(name); vid=Video(name); vid.setMinimumHeight(250); a.addWidget(vid,1); setattr(self,attr,vid); row.addWidget(w,1)
        v.addLayout(row,1); w,a=panel('Extracted features'); g=QGridLayout()
        for i,name in enumerate(FEATURES):
            l=label('—','metric'); self.feature_labels.append(l); c=QVBoxLayout(); c.addWidget(label(name.replace('_',' ').title(),'subtitle')); c.addWidget(l); g.addLayout(c,i//3,i%3)
        a.addLayout(g); self.vision_status=label('No camera data'); a.addWidget(self.vision_status); v.addWidget(w)
    def build_twin(self):
        v=self.page(); w,a=panel('Floodgate schematic'); self.twin=Twin(); a.addWidget(self.twin,1); v.addWidget(w,1)
        row=QHBoxLayout()
        for title,key,sub in [('Servo angle','servo','Commanded angle, not feedback'),('Indicator LED','led','PA3 · command'),('Buzzer','buzzer','PA4 · command')]: row.addWidget(self.metric_card(title,key,sub),1)
        v.addLayout(row); v.addWidget(label('Water is symbolic. The diagram does not estimate water height or measure physical gate position.','subtitle'))
    def build_fsm(self):
        v=self.page(); w,a=panel('Live firmware logic'); a.addWidget(label('Q(next) = L · (U + H + Q)','metric')); self.fsm_live=label('U = —       H = —       L = —       Q = —','status'); a.addWidget(self.fsm_live); self.fsm_note=label('Q is the state reported after the firmware update.'); a.addWidget(self.fsm_note); v.addWidget(w)
        w,a=panel('Interactive truth table • offline calculation'); controls=QHBoxLayout(); self.bits=[]
        for name in ['U','H','L','Q previous']:
            cb=QCheckBox(name); cb.toggled.connect(self.calc_fsm); controls.addWidget(cb); self.bits.append(cb)
        a.addLayout(controls); self.calc=label('Q(next) = 0','status'); a.addWidget(self.calc); self.truth=table(['U','H','L','Q previous','Q next']); rows=[]
        for n in range(16):
            u,h,l,q=[(n>>j)&1 for j in (3,2,1,0)]; rows.append([u,h,l,q,int(l and (u or h or q))])
        fill_table(self.truth,rows); self.truth.setMinimumHeight(320); a.addWidget(self.truth); v.addWidget(w,1); self.calc_fsm()
    def calc_fsm(self,*_):
        u,h,l,q=[int(b.isChecked()) for b in self.bits]; qn=int(l and (u or h or q)); set_color(self.calc,f'Q(next) = {qn}   /   '+('OPEN' if qn else 'CLOSED'),GREEN if qn else BLUE); self.truth.selectRow(u*8+h*4+l*2+q)
    def build_signals(self):
        v=self.page(); control=QHBoxLayout(); control.addWidget(label('Time window')); self.window=QComboBox(); self.window.addItems(['10','30','60','120']); self.window.setCurrentText('30'); control.addWidget(self.window); control.addWidget(label('seconds')); self.auto=QCheckBox('Auto scale analog'); self.auto.setChecked(True); control.addWidget(self.auto); control.addStretch(); v.addLayout(control)
        self.plots=[Plot('Ultrasonic distance',[('distance',BLUE)],'cm'),Plot('Water level ADC',[('adc',GREEN)],'counts'),Plot('NN confidence',[('confidence',YELLOW)],'%'),Plot('Digital timing diagram',[(k,BLUE if k in ('U','H','Q') else GREEN) for k in ['U','H','L','Q','LED','Buzzer']],digital=True)]
        grid=QGridLayout(); grid.setSpacing(10)
        for i,plot in enumerate(self.plots): grid.addWidget(plot,i//2,i%2)
        v.addLayout(grid,1)
    def build_nn(self):
        v=self.page(); w,a=panel('Multi-layer perceptron'); a.addWidget(label('9 → 32 → 16 → 4','metric')); a.addWidget(label('HSV + geometry → StandardScaler → ReLU hidden layers → four classes','subtitle')); self.nn_live=label('Live confidence — | Inference — | FPS —','section'); a.addWidget(self.nn_live); v.addWidget(w)
        w,a=panel('Saved model evaluation'); self.nn_scores=label(''); a.addWidget(self.nn_scores); self.nn_table=table(['Actual / predicted','DOWN','UP','NO_OBJECT','TRANSITION']); self.nn_table.setMinimumHeight(160); a.addWidget(self.nn_table)
        self.loss=Plot('Training loss · iteration',[('loss',BLUE)],'loss'); self.loss.iterations=True; a.addWidget(self.loss); self.nn_note=label('The internal split is not independent-session validation.','subtitle'); a.addWidget(self.nn_note); a.addWidget(button('Reload training evidence',self.load_nn)); v.addWidget(w,1); self.load_nn()
    def load_nn(self):
        folder=BASE/'nn_results'; self.nn_scores.setText('Training evidence not found in nn_results.'); self.nn_table.setRowCount(0); self.loss.put([])
        try:
            m=json.loads((folder/'metrics.json').read_text()); self.nn_scores.setText(f"Train {m['training_accuracy']:.2%}   Validation {m['validation_accuracy']:.2%}   Test {m['testing_accuracy']:.2%}\nMacro F1 {m['macro_f1']:.4f}   Samples {m['total_samples']}   Final loss {m['final_loss']:.6f}")
        except Exception: pass
        try:
            cm=pd.read_csv(folder/'confusion_matrix.csv',index_col=0); fill_table(self.nn_table,[[str(i),*row.tolist()] for i,row in cm.iterrows()])
        except Exception: pass
        try:
            d=pd.read_csv(folder/'training_loss.csv')
            data=[{'t':float(r.iteration),'loss':float(r.loss)} for r in d.itertuples()]
            self.loss.put(data,max(1,int(d.iteration.iloc[-1])-int(d.iteration.iloc[0])),True)
            self.nn_note.setText(f'Loss: {d.loss.iloc[0]:.6f} → {d.loss.iloc[-1]:.6f}. Internal split is not independent-session validation.')
        except Exception: self.nn_note.setText('Training loss unavailable. Internal split is not independent-session validation.')
    def build_logger(self):
        v=self.page(); w,a=panel('Session statistics'); self.log_summary=label('No session','section'); a.addWidget(self.log_summary); self.bars={}
        for status in STATUSES:
            r=QHBoxLayout(); l=label(status); l.setMinimumWidth(185); r.addWidget(l); b=QProgressBar(); b.setRange(0,100); b.setTextVisible(False); b.setStyleSheet('QProgressBar::chunk {background:'+COLORS.get(status,BLUE)+'; border-radius:4px;}'); r.addWidget(b,1); n=label('0'); n.setMinimumWidth(55); r.addWidget(n); self.bars[status]=(b,n); a.addLayout(r)
        controls=QHBoxLayout(); controls.addWidget(button('Export session CSV',self.export)); controls.addWidget(button('Open log folder',self.open_folder)); controls.addStretch(); a.addLayout(controls); v.addWidget(w)
        w,a=panel('Latest samples'); self.log_table=table(['Time','Distance cm','ADC','UHL','Q','NN','Confidence','Verification']); self.log_table.setMinimumHeight(240); self.log_table.horizontalHeader().setSectionResizeMode(7,QHeaderView.ResizeMode.ResizeToContents); a.addWidget(self.log_table); v.addWidget(w,1)
    def build_info(self):
        v=self.page(); w,a=panel('Hardware interface'); t=table(['Component','Pin / connection','Function']); fill_table(t,[['US100','PB0 / PB1','Distance; U trigger 2 < cm ≤ 15'],['Water level','PA1 ADC','H = 1 when ADC ≥ 800'],['Float switch','PA2','L = 1 UP; L = 0 DOWN'],['MG90S servo','PA0','Q: 0° closed / 90° open'],['LED','PA3','Gate command indicator'],['Buzzer','PA4','Alarm command'],['DroidCam','Camera index 1','Blue cap HSV + MLP'],['STM32 USB CDC','COM8 / 115200','10-field telemetry']]); t.setMinimumHeight(300); a.addWidget(t); v.addWidget(w)
        w,a=panel('Operating notes'); a.addWidget(label('Camera zones: left X < 370 = UP; right X > 430 = DOWN; between = TRANSITION. Frame 800 × 600.\nSTM32 sends approximately every 150 ms plus acquisition time; a packet older than 750 ms is invalid.\nVision is verification only, never a command to the STM32.\nThe blue cap is a manually moved dry-test proxy, not a measured water level.\nReplay uses recorded readings without opening serial or camera.')); v.addWidget(w); v.addStretch()
    def refresh(self):
        current=self.port.currentText(); self.port.clear(); self.port.addItems(sorted({p.device for p in list_ports.comports()}|{current or 'COM8'})); self.port.setCurrentText(current or 'COM8')
    def reset_session(self):
        self.count.clear(); self.history.clear(); self.recent.clear(); self.lastlog=0; self.start=time.monotonic(); self.packet=None; self.cam=None; self.received=0
    def connect(self):
        if self.mode!='OFFLINE' or any(w.is_alive() for w in self.workers): return
        try:
            model=joblib.load(BASE/'nn_results'/'floodgate_nn.joblib')
            folder=BASE/'dashboard_results'; folder.mkdir(exist_ok=True); self.path=folder/f'dashboard_v2_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
            self.log=self.path.open('w',newline='',encoding='utf-8'); self.writer=csv.writer(self.log)
            self.writer.writerow(['timestamp',*FIELDS,'distance_cm','serial_valid','serial_age_ms',*FEATURES,'rule_state','nn_state','confidence','inference_ms','fps','verification']); self.log.flush()
        except Exception as e:
            if self.log: self.log.close(); self.log=None
            QMessageBox.warning(self,'Setup error',str(e)); return
        self.reset_session(); self.stop.clear(); self.err=self.ce='Connecting'; self.mode='LIVE'; self.workers=[threading.Thread(target=self.serial_worker,args=(self.port.currentText(),),daemon=True),threading.Thread(target=self.camera_worker,args=(self.idx.value(),model),daemon=True)]
        for w in self.workers: w.start()
    def serial_worker(self,port):
        try:
            with serial.Serial(port,115200,timeout=.1) as s:
                buf=b''
                while not self.stop.is_set():
                    buf+=s.read(min(s.in_waiting or 1,4096))
                    while b'\n' in buf:
                        line,buf=buf.split(b'\n',1)
                        try: p=parse_packet(line)
                        except (ValueError,UnicodeError): continue
                        with self.lock: self.packet=p; self.received=time.monotonic(); self.err=''
                    if len(buf)>4096: buf=b''
        except Exception as e:
            with self.lock: self.packet=None; self.err=str(e)
    def camera_worker(self,idx,model):
        cap=None
        try:
            for backend in (cv2.CAP_DSHOW,cv2.CAP_MSMF):
                c=cv2.VideoCapture(idx,backend); ok,frame=c.read() if c.isOpened() else (False,None)
                if ok and frame is not None: cap=c; break
                c.release()
            if cap is None: raise RuntimeError('DroidCam unavailable')
            prev=time.monotonic()
            while not self.stop.is_set():
                ok,frame=cap.read()
                if not ok or frame is None: raise RuntimeError('Camera frame unavailable')
                frame=cv2.resize(frame,(800,600)); f,mask=extract(frame); t=time.perf_counter()
                prob=model.predict_proba(pd.DataFrame([f],columns=FEATURES))[0]; i=int(np.argmax(prob)); state=CLASSES[int(model.classes_[i])]; ms=(time.perf_counter()-t)*1000; now=time.monotonic(); fps=1/max(now-prev,.000001); prev=now
                with self.lock: self.cam=(frame,mask,f,state,float(prob[i]),ms,fps,now); self.ce=''
        except Exception as e:
            with self.lock: self.cam=None; self.ce=str(e)
        finally:
            if cap is not None: cap.release()
    def disconnect(self,*_):
        self.stop.set(); self.mode='OFFLINE'; self.paused=False; self.pause_btn.setText('Pause')
        if self.log: self.log.close(); self.log=None
        self.pause_btn.setEnabled(False)
    def load_replay(self):
        if self.mode!='OFFLINE' or any(w.is_alive() for w in self.workers): return
        name,_=QFileDialog.getOpenFileName(self,'Choose recorded fusion or dashboard CSV',str(BASE),'CSV (*.csv)')
        if name: self.start_replay(name)
    def start_replay(self,name):
        try:
            d=pd.read_csv(name)
            if not set(FIELDS+['timestamp','nn_state','verification','serial_valid']).issubset(d.columns): raise ValueError('Choose a fusion_results or dashboard_results CSV.')
            ts=pd.to_datetime(d.timestamp,errors='raise'); elapsed=(ts-ts.iloc[0]).dt.total_seconds().clip(lower=0).to_numpy()
            if len(d)==0 or not np.isfinite(elapsed).all() or np.any(np.diff(elapsed)<0): raise ValueError('Invalid timestamps')
            self.replay=d.to_dict('records'); self.replay_times=elapsed; self.replay_i=0; self.reset_session(); self.mode='REPLAY'; self.path=Path(name); self.replay_clock=time.monotonic(); self.paused=False; self.pause_btn.setEnabled(True)
        except Exception as e: QMessageBox.warning(self,'Replay error',str(e))
    def pause_replay(self):
        if self.mode!='REPLAY': return
        if self.paused:
            self.replay_clock+=time.monotonic()-self.pause_time; self.pause_btn.setText('Pause')
        else: self.pause_time=time.monotonic(); self.pause_btn.setText('Resume')
        self.paused=not self.paused
    def export(self):
        if not self.path or not self.path.exists(): QMessageBox.information(self,'Export','No CSV session available.'); return
        name,_=QFileDialog.getSaveFileName(self,'Save copy',self.path.name,'CSV (*.csv)')
        if name and Path(name).resolve()!=self.path.resolve():
            try:
                if self.log: self.log.flush()
                shutil.copyfile(self.path,name)
            except OSError as e: QMessageBox.warning(self,'Export',str(e))
    def open_folder(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        folder=self.path.parent if self.path else BASE/'dashboard_results'; folder.mkdir(exist_ok=True); QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
    def record(self,t,p,f,state,confidence,ms,fps,status,stamp):
        dist=p['distance_raw']/100 if p and p['distance_raw']>=0 else None
        r={'t':t,'distance':dist,'adc':p['adc'] if p else None,'confidence':confidence*100 if confidence is not None else None}
        for key in ['U','H','L','Q']: r[key]=p[key] if p else None
        r['LED']=p['led_command'] if p else None; r['Buzzer']=p['buzzer_command'] if p else None
        self.history.append(r); self.count[status]+=1; self.recent.appendleft([stamp[11:23],f'{dist:.2f}' if dist is not None else '—',p['adc'] if p else '—',''.join(str(p[k]) for k in ['U','H','L']) if p else '—',p['Q'] if p else '—',state,f'{confidence:.2%}' if confidence is not None else '—',status])
    @staticmethod
    def number(r,k):
        try:
            n=float(r.get(k)); return n if math.isfinite(n) else None
        except (TypeError,ValueError): return None
    def replay_row(self,i):
        r=self.replay[i]; val=self.number; p=None
        if val(r,'serial_valid')==1 and all(val(r,k) is not None for k in FIELDS): p={k:int(val(r,k)) for k in FIELDS}
        f=[val(r,k) for k in FEATURES]; f=f if all(x is not None for x in f) else None
        return p,f,str(r['nn_state']),val(r,'confidence'),val(r,'inference_ms'),val(r,'fps'),str(r['verification']),val(r,'serial_age_ms'),str(r['timestamp'])
    def tick(self):
        now=time.monotonic(); p=f=None; state='CAMERA_ERROR'; conf=ms=fps=age=None; status='OFFLINE'; frame=mask=None
        if self.mode=='LIVE':
            with self.lock: packet=self.packet; received=self.received; c=self.cam; err=self.err; ce=self.ce
            age=(now-received)*1000 if packet is not None else None; p=packet if age is not None and age<=750 else None
            if c and now-c[7]<=1: frame,mask,f,state,conf,ms,fps,_=c
            status=verification(p,f,state)
            if now-self.lastlog>=.1:
                self.lastlog=now; stamp=datetime.now().isoformat(timespec='milliseconds')
                self.record(now-self.start,p,f,state,conf,ms,fps,status,stamp)
                try:
                    self.writer.writerow([stamp,*[p[k] if p else '' for k in FIELDS],p['distance_raw']/100 if p and p['distance_raw']>=0 else '',int(p is not None),round(age,2) if age is not None else '',*(f or ['']*9),rule(f) if f else 'CAMERA_ERROR',state,conf,ms,fps,status]); self.log.flush()
                except OSError as e: self.disconnect(); QMessageBox.warning(self,'Logging failed',str(e))
            self.health.setText(f"STM32: {'valid' if p else err or 'stale'}   |   Packet age: {age:.0f} ms" if age is not None else f'STM32: {err or "waiting"}')
            self.health.setText(self.health.text()+f"   |   Vision: {'valid' if f else ce or 'stale'}")
            self.footer.setText('Recording: '+str(self.path))
        elif self.mode=='REPLAY':
            elapsed=(self.pause_time if self.paused else now)-self.replay_clock
            while self.replay_i<len(self.replay) and self.replay_times[self.replay_i]<=elapsed:
                vals=self.replay_row(self.replay_i); self.record(float(self.replay_times[self.replay_i]),*vals[:7],vals[8]); self.replay_i+=1
            i=max(0,self.replay_i-1); p,f,state,conf,ms,fps,status,age,_=self.replay_row(i)
            self.health.setText('Recorded telemetry • camera pixels are not stored in CSV')
            self.footer.setText(f'Replay: {self.path.name}  |  {self.replay_i}/{len(self.replay)} rows'+('  •  finished' if self.replay_i==len(self.replay) else ''))
        else:
            self.health.setText('STM32 offline • Vision offline'); self.footer.setText('Offline • '+('Last file: '+str(self.path) if self.path else 'Connect or replay recorded data'))
        self.render(p,f,state,conf,ms,fps,status,age,frame,mask)
    def render(self,p,f,state,conf,ms,fps,status,age,frame,mask):
        active=self.mode!='OFFLINE'; busy=any(w.is_alive() for w in self.workers)
        self.conn.setEnabled(not active and not busy); self.replay_btn.setEnabled(not active and not busy); self.disc.setEnabled(active); self.refresh_btn.setEnabled(not active); self.port.setEnabled(not active); self.idx.setEnabled(not active)
        set_color(self.badge,'● REPLAY' if self.mode=='REPLAY' else '● LIVE' if active and p and f else '● DEGRADED' if active else '● OFFLINE',BLUE if self.mode=='REPLAY' else GREEN if active and p and f else YELLOW if active else MUTED)
        fl=('UP' if p['L'] else 'DOWN') if p else '—'; gate=('OPEN' if p['Q'] else 'CLOSED') if p else '—'; d=p['distance_raw']/100 if p and p['distance_raw']>=0 else None
        for k,val in {'distance':f'{d:.2f} cm' if d is not None else '—','adc':str(p['adc']) if p else '—','float':fl,'gate':gate,'servo':f"{p['servo_command_deg']}°" if p else '—','led':('ON' if p['led_command'] else 'OFF') if p else '—','buzzer':('ON' if p['buzzer_command'] else 'OFF') if p else '—'}.items(): set_color(self.values[k],val,GREEN if val in ('UP','OPEN','ON') else FG)
        self.sub['distance'].setText(f'US100 · U = {p["U"] if p else "—"} · threshold 15 cm'); self.sub['adc'].setText(f'ADC · H = {p["H"] if p else "—"} · threshold 800'); self.sub['float'].setText(f'PA2 · L = {p["L"] if p else "—"}'); self.sub['gate'].setText(f'FSM · Q = {p["Q"] if p else "—"}')
        set_color(self.over_status,status,COLORS.get(status,MUTED)); self.over_detail.setText(f'Physical float: {fl}\nCamera NN: {state if f else "UNAVAILABLE"}\nRule-based: {rule(f) if f else "—"}')
        self.over_act.setText(f'Servo {self.values["servo"].text()}  ·  LED {self.values["led"].text()}\nBuzzer {self.values["buzzer"].text()}'); self.over_count.setText(str(sum(self.count.values())))
        perf=(f'Confidence {conf:.2%}  |  Inference {ms:.2f} ms  |  FPS {fps:.1f}' if conf is not None and ms is not None and fps is not None else 'Camera metrics unavailable')
        self.over_cam.setText(perf); self.nn_live.setText(perf); self.vision_status.setText(f'NN: {state}  •  Rule: {rule(f) if f else "—"}  •  {perf}')
        note='Replay: no video stored' if self.mode=='REPLAY' else 'Camera unavailable' if active else 'Connect DroidCam to view feed'
        page=self.stack.currentIndex()
        if page==0: self.over_video.put(frame,note,f if self.mode=='REPLAY' else None)
        if page==1:
            self.vision_video.put(frame,note,f if self.mode=='REPLAY' else None); self.mask_video.put(mask,note)
            for i,l in enumerate(self.feature_labels): l.setText(f'{f[i]:.3f}' if f and i>=3 else str(int(f[i])) if f else '—')
        if page==2: self.twin.put(p)
        self.fsm_live.setText('    '.join(f'{k} = {p[k] if p else "—"}' for k in ['U','H','L','Q']))
        if page==4:
            for plot in self.plots: plot.put(list(self.history),int(self.window.currentText()),self.auto.isChecked())
        total=sum(self.count.values()); self.log_summary.setText(f'{total} samples  |  Verified {self.count["VERIFIED UP"]+self.count["VERIFIED DOWN"]}  |  Mismatch {self.count["MISMATCH"]}')
        for key,(bar,n) in self.bars.items(): bar.setValue(round(self.count[key]/max(total,1)*100)); n.setText(str(self.count[key]))
        if page==6 and time.monotonic()-self.last_render>.4: fill_table(self.log_table,list(self.recent)[:60]); self.last_render=time.monotonic()
    def closeEvent(self,e): self.disconnect(); e.accept()

if __name__=='__main__':
    app=QApplication(sys.argv); app.setStyle('Fusion'); app.setStyleSheet(STYLE)
    window=App(); window.showMaximized()
    if len(sys.argv)>1: window.start_replay(sys.argv[1])
    sys.exit(app.exec())
