from rung23_ladder import *
def stage():
    data=[key22b.scenes(23510000+i) for i in range(9)]
    torch.save(data,cache/'rung23_b2.pt')
    ns=globals().copy()
    for f in (scenes,run):
        src=inspect.getsource(f).replace("rung23_b.pt","rung23_b2.pt").replace("seed in range(2)","seed in (2,3)")
        exec(src,ns)
    ns['scenes']()
    for i in (2,3):
        for law in ('color','mirror'):ns['run'](i,law)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='b':stage()
        elif t[0].isdigit():
            cls=bind(int(t[0]),t[1:])
            seven(2,t,lambda b:cls(b.net,512,b.genes,'on'))
        else:seven(2,t)
