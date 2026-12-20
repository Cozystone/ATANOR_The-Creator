from vital5 import *
def score(tag,ga,gb):
    net=birth();m=model(net,work/f'{tag}_1500.pt')
    with torch.no_grad():
        m.slope[0].mul_(ga);m.slope[1].mul_(gb)
    l,y=life(net,m,'on',9991200,256,384,None,None,False)
    res=json.loads((dst/f'vital5_{tag}_1500.json').read_text())
    res['on']=[float(y.mean()),float(l[:,192:,0].mean())]
    name=f'g{tag}_{ga}_{gb}'
    print(name,res,flush=True)
    torch.save(m.state_dict(),work/(name+'.pt'))
    (dst/f'vital5_{name}.json').write_text(json.dumps(res))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for a,b in [(1,0),(0,1),(1,.2),(1.4,.2)]:score(tag,a,b)
