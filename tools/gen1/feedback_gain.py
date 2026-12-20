from omit_read import np,root,ci
def read(m):
    rows=[]
    for s in range(9960101,9960104):
        with np.load(root/f'feedback_{s}_{m}_A.npz') as a:
            rows.append(np.column_stack([a["i"],a["t"],a["z"][:,:,1:3].max(1)]))
    return np.concatenate(rows)
base=read('fixed')
v={}
for m in ('fixed','manual','center','motor','gainonly','amplitude','force'):
    x=read(m)
    assert np.array_equal(x[:,:2],base[:,:2])
    print(m,len(x),x[:,2:].mean(0))
    v[m]=x[:,2]
for a,b in [('gainonly','center'),('amplitude','motor'),('amplitude','gainonly'),('force','amplitude'),('manual','force')]:
    print(a,b,ci(v[a]-v[b]))
