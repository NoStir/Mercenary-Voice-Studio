"""Small, native Tk controls and original line icons for the Windows studio."""
import tkinter as tk
from PIL import Image,ImageDraw,ImageTk

PAPER="#F3F0E8"
INK="#282925"
MUTED="#696B63"
BAR="#222626"
BAR2="#303635"
SUB="#AFB6B0"
WHITE="#FFFDF7"
EDGE="#D8D5CA"
RUST="#C94621"
DARKRUST="#AE3518"
EMBER="#FA8752"
HOVER="#383F3D"
ADOBE="#F9E3D5"
FONT="Segoe UI"
BOLD="Segoe UI Semibold"

def icon_art(icon,size,color):
    n=size*4
    im=Image.new("RGBA",(n,n),(0,0,0,0)); pen=ImageDraw.Draw(im)
    def p(*args): return tuple(round(v*n/32) for v in args)
    def line(*pts,w=2.4):
        pen.line(p(*pts),fill=color,width=max(1,round(w*n/32)),joint="curve")
    def poly(*pts): pen.polygon(p(*pts),fill=color)
    def oval(a,b,c,d,fill=False,w=2.3):
        pen.ellipse(p(a,b,c,d),fill=color if fill else None,outline=color,width=max(1,round(w*n/32)))
    def rect(a,b,c,d):pen.rectangle(p(a,b,c,d),fill=color)
    if icon in ("waves","mini"):
        for x,v in zip([3,9.5,16,22.5,29],[5,14,25,17,8]):
            pen.rounded_rectangle(p(x-1.7,16-v/2,x+1.7,16+v/2),radius=max(1,n//20),fill=color)
    if icon=="Scout":
        poly(1,6,22,6,29,11,18,25,12,25,19,15,9,15,6,12,20,12,22,10,4,10)
        poly(10,18,16,18,14,21,12,21)
    elif icon=="Soldier":
        poly(9,20,17,10,23,6,28,5,27,11,24,15,14,24)
        poly(9,19,4,19,8,14,15,12)
        poly(15,24,15,29,20,23,21,18)
        line(9,24,4,29,w=2.6)
    elif icon=="Pyro":
        poly(17,2,22,10,23,14,26,11,27,18,26,23,23,27,18,29,19,25,21,22,19,17,15,14,14,19,11,22,12,26,15,29,9,27,5,22,5,17,8,11,9,16,12,13,16,8)
    elif icon=="Demoman":
        oval(4,10,23,29,True)
        line(16,12,19,7,22,7,24,5,w=3)
        for a in ((25,2,25,5),(26,6,30,6),(26,8,29,11)): line(*a,w=2)
    elif icon=="Heavy":
        for x in [4,13,22]:
            poly(x,11,x+1,8,x+3,4,x+5,8,x+6,11,x+6,23,x,23)
            rect(x,25,x+6,27)
    elif icon=="Engineer":
        poly(4,24,15,13,15,8,20,4,24,4,20,9,23,13,29,9,28,14,23,19,18,19,8,29)
        oval(3.5,22.5,10,29,True)
    elif icon=="Medic":
        poly(11,4,21,4,21,11,28,11,28,21,21,21,21,28,11,28,11,21,4,21,4,11,11,11)
    elif icon=="Sniper":
        oval(5,5,27,27)
        for a in ((16,1,16,11),(16,21,16,31),(1,16,11,16),(21,16,31,16)):line(*a)
        oval(14,14,18,18,True)
    elif icon=="Spy":
        poly(5,10,9,3,23,3,27,10,22,12,10,12)
        line(1,12,31,12,w=2)
        poly(5,17,14,19,13,23,8,22)
        poly(27,17,18,19,19,23,24,22)
        line(14,19,18,19)
        poly(11,26,21,26,16,30)
    elif icon=="play":poly(9,4,28,16,9,28)
    elif icon=="stop":rect(7,7,25,25)
    elif icon=="folder":
        line(3,25,3,7,12,7,15,10,28,10,28,25,3,25,w=2.4);line(3,14,28,14,w=2)
    elif icon=="library":
        for y in [7,16,25]:
            line(3,y,8,y,w=3);line(11,y,29,y,w=2.6)
    elif icon=="save":
        line(16,3,16,21,9,14,w=2.5);line(16,21,23,14,w=2.5)
        line(4,20,4,27,28,27,28,20,w=2.5)
    elif icon=="back":
        line(26,16,5,16,15,6);line(5,16,15,26)
    elif icon=="forward":
        line(6,16,27,16,17,6);line(27,16,17,26)
    elif icon=="check":
        line(4,17,12,25,28,7,w=3.4)
    elif icon=="dot":
        oval(10,10,22,22,True)
    return im.resize((size,size),Image.Resampling.LANCZOS)

def app_icon(n=128):
    result=Image.new("RGBA",(n,n),(0,0,0,0))
    pen=ImageDraw.Draw(result)
    pen.rounded_rectangle((0,0,n-1,n-1),radius=n//4,fill=BAR)
    center=icon_art("waves",round(n*.72),EMBER)
    result.alpha_composite(center,((n-center.width)//2,(n-center.height)//2))
    return result

class Theme:
    def __init__(self,root):
        self.root=root
        self.scale=max(.72,min(2,root.winfo_fpixels("1i")/96,(root.winfo_screenheight()-82)/630,(root.winfo_screenwidth()-36)/900))
        self.pictures={}
        self.icon=ImageTk.PhotoImage(app_icon())
        root.iconphoto(True,self.icon)
    def px(self,value): return round(self.scale*value)
    def font(self,size,bold=False,face=None):
        return (face or (BOLD if bold else FONT),-self.px(size))
    def pic(self,name,size,color):
        key=name,size,color
        if key not in self.pictures:
            self.pictures[key]=ImageTk.PhotoImage(icon_art(name,self.px(size),color))
        return self.pictures[key]
    def label(self,master,text="",size=14,color=INK,bg=None,bold=False,**kw):
        return tk.Label(master,text=text,font=self.font(size,bold),fg=color,bg=bg or master["bg"],
                        bd=0,padx=0,pady=0,highlightthickness=0,**kw)

def rounded(canvas,x,y,w,h,r,fill):
    if w<=0 or h<=0:return
    r=min(r,w//2,h//2)
    canvas.create_polygon(x+r,y,x+w-r,y,x+w,y,x+w,y+r,
        x+w,y+h-r,x+w,y+h,x+w-r,y+h,x+r,y+h,x,y+h,x,y+h-r,x,y+r,x,y,
        fill=fill,outline="",smooth=True,splinesteps=18)

class Button(tk.Canvas):
    def __init__(self,master,ui,text,command,*,icon=None,width=118,height=40,kind="neutral",
                 size=14,icon_size=18,left=False,radius=7):
        super().__init__(master,bg=master["bg"],bd=0,highlightthickness=0,relief="flat",
                         width=ui.px(width),height=ui.px(height),takefocus=1,cursor="hand2")
        self.ui=ui;self.text=text;self.icon=icon;self.kind=kind;self.command=command
        self.size=size;self.icon_size=icon_size;self.left=left;self.radius=radius
        self.active=True;self.selected=False;self.hover=False;self.down=False
        self.bind("<Configure>",self.redraw)
        self.bind("<FocusIn>",self.redraw);self.bind("<FocusOut>",self.redraw)
        self.bind("<Enter>",lambda e:self.over(True))
        self.bind("<Leave>",lambda e:self.over(False))
        self.bind("<ButtonPress-1>",self.press)
        self.bind("<ButtonRelease-1>",self.release)
        self.bind("<Return>",self.invoke); self.bind("<space>",self.invoke)
    def over(self,yes):
        self.hover=yes
        if not yes: self.down=False
        self.redraw()
    def press(self,e):
        if self.active: self.down=True;self.redraw()
    def release(self,e):
        run=self.active and self.down and 0<=e.x<self.winfo_width() and 0<=e.y<self.winfo_height()
        self.down=False
        self.redraw()
        if run:self.invoke()
    def invoke(self,e=None):
        if self.active:self.command()
        return "break"
    def change(self,**kw):
        for k,v in kw.items():setattr(self,k,v)
        self.configure(cursor="hand2" if self.active else "arrow",takefocus=int(self.active))
        self.redraw()
    def redraw(self,e=None):
        self.delete("all")
        w,h=self.winfo_width(),self.winfo_height()
        if min(w,h)<4: return
        px=self.ui.px
        fg,bg=INK,("#E2DED4" if self.hover else "#E9E5DA")
        if self.kind=="primary":fg,bg=WHITE,(DARKRUST if self.hover else RUST)
        elif self.kind=="play":fg,bg=BAR,("#FFA577" if self.hover else EMBER)
        elif self.kind=="class":
            fg,bg=(BAR,EMBER) if self.selected else ("#F5F0E6",HOVER if self.hover else BAR)
        elif self.kind=="dark":
            fg,bg=WHITE,("#464F4C" if self.hover else BAR2)
        elif self.kind=="flat":
            fg,bg=(RUST if self.hover else MUTED),self["bg"]
        elif self.kind=="ghost":
            fg,bg=(WHITE if self.hover else "#CFD5CC"),self["bg"]
        elif self.kind=="cancel":fg,bg=DARKRUST,ADOBE
        if not self.active:
            fg,bg=("#8B918C",BAR2) if self.kind in ("dark","play","ghost") else ("#918F86","#E8E4DB")
        if self.focus_get()==self:
            rounded(self,0,0,w,h,px(self.radius),EMBER if bg!=EMBER else WHITE)
            rounded(self,2,2,w-4,h-4,px(self.radius),bg)
        else:rounded(self,0,0,w,h,px(self.radius),bg)
        font=self.ui.font(self.size,True)
        cy=h//2+(1 if self.down else 0)
        iconw=px(self.icon_size) if self.icon else 0
        gap=px(12 if self.left else 8) if self.icon and self.text else 0
        item=self.create_text(0,cy,anchor="w",text=self.text,fill=fg,font=font)
        box=self.bbox(item)
        tw=box[2]-box[0] if self.text else 0
        left=px(14) if self.left else (w-iconw-gap-tw)//2
        self.coords(item,left+iconw+gap,cy)
        if self.icon:
            c=SUB if self.kind=="class" and not self.selected and self.active else fg
            self.create_image(left,cy,anchor="w",image=self.ui.pic(self.icon,self.icon_size,c))
        if self.selected and self.kind=="class":
            self.create_image(w-px(20),cy,image=self.ui.pic("waves",15,BAR))

