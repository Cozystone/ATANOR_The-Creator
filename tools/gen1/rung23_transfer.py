from rung23_second import *
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='b':
            ns=globals().copy()
            for f in (scenes,run):
                exec(inspect.getsource(f).replace("rung23_b.pt","rung23_b3.pt").replace("seed in range(2)","seed in (4,5)"),ns)
            ns['scenes']()
            for i in (4,5):
                for law in ('color','mirror'):ns['run'](i,law)
        elif tag[0].isdigit():
            cls=bind(int(tag[0]),tag[1:])
            seven(3,tag,lambda b:cls(b.net,512,b.genes,'on'))
        else:seven(3,tag)
