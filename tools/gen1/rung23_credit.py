from rung23_fit import *
@torch.no_grad()
def audit(seed):
    a=data(seed)
    q=vital5_smooth.regress(a,2)
    act=a[:,137].long()
    valid=q.amax(1)>q.amin(1)
    out=dict(rows=len(q),hand_rows=int((act==4).sum()),hand_positive=int(((act==4)&(a[:,138]>.15)).sum()),hand_negative=int(((act==4)&(a[:,138]<-.15)).sum()),hand_active=int(((act==4)&valid).sum()),best=torch.bincount(q[valid].argmax(1),minlength=9).tolist(),tied=int((~valid).sum()))
    print(seed,out)
    return out
if __name__=='__main__':(dst/'rung23_credit.json').write_text(json.dumps([audit(i) for i in range(2)],indent=2))
