"""Persistent push test. Developed and checked by Astra (OpenAI Codex).

Run from the repository root with python tools/bench/astra_push_world.py
The ordinary picture and actions are unchanged. A first contact yields no
food. Later contacts with the stationary object feed the body. The other
object moves one free cell along the dominant axis of the push. Occupied
cells block motion. Object identities and key are for evaluation only.
This CPU smoke test checks the environment, not learned behavior.
"""
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="-1", S5_PRESSALL="1", S5_UNTOLD="1",
                  S5_UNTOLD_DARK="1", S5_HARM=".1", S5_FIX4="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch as t
from tools import og3_room as O
O.DEV = "cpu"
from tools import s5_room_core as R
R.set_cond(R.HOME)
t.set_num_threads(1)

def room(seed,n):
    w=R.make('untold',n,t.Generator().manual_seed(seed))
    w.map[:,1:-1,1:-1]=O.G.FLOOR
    w.pos[:]=t.tensor([4.5,4.5])
    w.head.zero_()
    w.present.zero_()
    for i,x in enumerate((5,3)):
        w.where[:,i]=t.tensor([x,4])
        w.map[:,x,4]=O.THING0+i
        w.present[:,i]=True
    w.t=R.SHOW
    w._remove=lambda idx,j:None
    w._place=lambda idx,j:None
    w.val.zero_()
    w.worth=lambda:w.val
    w.novel_tick=lambda:None
    return w

class World:
    def __init__(self,seed,n,reverse=False):
        self.r=r=room(seed,n)
        self.index=t.arange(n)
        self.key=t.randint(2,(n,),generator=t.Generator().manual_seed(seed+100000))
        if reverse:self.key=1-self.key
        self.count=t.zeros(n,dtype=t.long)
    def step(self,a):
        r=self.r
        r.val[self.index,self.key]=(self.count>0).float()*O.GAIN
        felt,obj,died=O.Room.step(r,a)
        hit=obj>=0
        self.count+=hit
        i=self.index[hit&(obj!=self.key)]
        j=obj[i]
        old=r.where[i,j]
        axes=t.stack([r.head[i].cos(),r.head[i].sin()],1)
        step=axes.sign().long()*t.nn.functional.one_hot(axes.abs().argmax(1),2)
        dest=old+step
        clear=(r.map[i,dest[:,0],dest[:,1]]==O.G.FLOOR)&(dest!=r.pos[i].long()).any(1)
        i,j,old,dest=[v[clear] for v in (i,j,old,dest)]
        r.map[i,old[:,0],old[:,1]]=O.G.FLOOR
        r.map[i,dest[:,0],dest[:,1]]=(O.THING0+j).to(r.map.dtype)
        r.where[i,j]=dest
        pushed=t.zeros(r.n,dtype=t.bool)
        pushed[i]=True
        return felt*10,obj,pushed

def check():
    w=World(350000,256)
    v=World(350000,256,True)
    assert t.equal(w.r.picture(),v.r.picture())
    act=t.full((256,),4)
    felt,obj,pushed=w.step(act)
    other=v.step(act)
    assert (obj==0).all() and t.equal(felt,other[0]) and t.equal(pushed,~other[2])
    assert (w.r.picture()!=v.r.picture()).flatten(1).any(1).all()
    _,distance=w.r.cast(w.r.head[:,None],step=.02,far=2.0)
    assert (distance[pushed,0]>O.G.REACH).all()
    assert (distance[~pushed,0]<=O.G.REACH).all()
    stationary=w.r.where.clone()
    for _ in range(6): w.step(pushed.long()*3)
    assert t.equal(stationary,w.r.where)
    f,k,_=w.step(act)
    assert (f>0).all() and t.equal(k,w.key)
    print('first same, opposite motion, visual difference, persistent, first informed next contact',len(f),'blind',float((w.key==0).float().mean()))
    for _ in range(200): w.step(t.zeros_like(act))
    assert not w.r.alive.any()
    f,k,pushed=w.step(act)
    assert (k<0).all() and not pushed.any() and not f.any()
    print('dead mask OK')

if __name__ == "__main__":
    check()
