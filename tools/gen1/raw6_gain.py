from raw6 import *
def screen(tag):
    net=birth()
    for i,(p,n) in enumerate([(1.4,.2),(.2,1.4),(1.,0.)]):
        m=load_raw(net,work/f'{tag}.pt')
        with torch.no_grad():
            m.slope[0].mul_(p);m.slope[1].mul_(n)
        l,y=sim(net,m,'on',9992000,256,384,None,None,False)
        v=[float(y.mean()),float(l[:,192:,0].mean())]
        print(tag,p,n,v,flush=True)
        out=f'{tag}g{i}'
        torch.save(dict(g=m.g,state=m.state_dict()),work/f'{out}.pt')
        (dst/f'raw6_{out}_on.json').write_text(json.dumps(v))
if __name__=='__main__':
    for tag in sys.argv[1:]:screen(tag)
