"""Transient motor depression, modulated by proprioceptive load and learned release."""
from assay import M,torch
class Soma:
    def __init__(s,n,mode):
        s.mode=mode
        s.f=torch.zeros(n,9,device=M.DEV)
        s.e=s.f.clone()
        s.good=s.f.clone()
        s.bad=s.f.clone()
        s.last=None
    def act(s,x,z):
        move=x[:,482:491]
        body=x[:,491:]
        if s.last is not None:
            load=(body-s.last).abs().sum(1,True)
            if s.mode=='flat':load=load*0
            # The extra load disappears as sensory feedback changes.
            s.f=.86*s.f+move/(1+8*load)
            s.e=.83*s.e+move
            event=x[:,480:481]
            s.good+=s.e*(event>.35)
            s.bad+=s.e*(event<-.35)
            s.e*=event.abs()<=.35
        s.last=body
        trust=(s.good-s.bad)/(1+s.good+s.bad)
        if s.mode in ('fatigue','flat'):trust=trust*0
        if s.mode=='miswire':trust=trust.roll(1,1)
        if s.mode=='learn':s.f.zero_()
        # no timer, fixed-order cycle, novelty value or random action
        score=z-.12*s.f*(1-trust)+.18*trust
        return score.argmax(1)
