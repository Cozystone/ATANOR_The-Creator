from pair34_stats import *
table('tag|N|terminal %|previous far only %|difference pp [95%]')
for t in ['A1','A3','A4']+tags[6:]:
    z=np.load(root/f'pair34_far{t}.npz')['rows']
    gap=z[:,1]-z[:,0]
    lo,hi=np.quantile(np.random.default_rng(3404).choice(gap,(4096,len(gap))).mean(1)*100,[.025,.975])
    row(t,len(z),*map(fmt,z.T),f'{100*gap.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
table('line|previous|terminal|cell only|pre only|far only|memory only')
for t in ['A1','A3','A4']:
    z=np.load(root/f'pair34_restore{t}.npz')
    row(t,*[fmt(z[k]) for k in ('all','none','cell','pre','far','mem32')])
table('line|update|survival %|dimension|dead %|saturated %')
for t in ['A1','A4']:
    for r in json.loads((root/f'pair34_focus{t}.json').read_text()):
        row(t,r['step'],fmt(r['survive']),round(r['dim'],2),fmt(r['dead']),fmt(r['sat']))
