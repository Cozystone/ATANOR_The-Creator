from omit_read import np,root,ci
import sys
count=int(sys.argv[1]) if len(sys.argv)>1 else 4
arms=['fixed_A','manual_A','fixed_B','manual_B','fixed_C','manual_C','center_A','motor_A','force_A','fixed_lag','manual_lag']
def read(m):
    keys=[];zs=[]
    for s in range(9960100,9960100+count):
        with np.load(root/f'feedback_{s}_{m}.npz') as a:
            keys.extend(zip([s]*len(a['i']),a['i'],a['t']))
            zs.append(a['z'])
    return keys,np.concatenate(zs)
keys,z=read('fixed_A');data={}
for m in arms:
    k,a=read(m)
    assert keys==k
    data[m]=a
    print(m,len(k),a[:,:8,1].max(1).sum(),a[:,:,1:3].max(1).sum(0))
for m in ['fixed','manual']:
    assert np.array_equal(data[m+'_B'][:,0],data[m+'_C'][:,0])
    same=data[m+'_A'][:,0,0]==data[m+'_B'][:,0,0]
    print(m,'unchanged first action',same.sum(),'subsequent B C action differences on sham',
          np.any(data[m+'_B'][same,:,0]!=data[m+'_C'][same,:,0],1).sum())
for t,col in [(32,1),(8,1),(32,2)]:
    a,b,c,d,e,f,g,h,j,u,v=[data[m][:,:t,col].max(1).astype(float) for m in arms]
    print(t,col)
    for name,diff in dict(gap=b-a,f_live=c-e,m_live=d-f,interaction=d-f-c+e,
         f_lag=a-u,m_lag=b-v,delay_interaction=b-v-a+u,
         offset=g-a,motor=h-g,force=j-h,rest=b-j).items():
        print(name,ci(diff),(diff>0).sum(),(diff<0).sum())

same_start=(data['fixed_A'][:,0,0]==data['manual_A'][:,0,0])
turned=(data['fixed_A'][:,0,0]!=data['fixed_B'][:,0,0])
sel=same_start&turned
for name in ('fixed','manual'):
    def reach(x):return data[name+'_'+x][:,:,1].max(1).astype(float)
    boost=reach('B')-reach('C')
    print(name,'shared initial command and actually changed',sel.sum(),ci(boost[sel]))
    if name=='fixed':initial=boost
    else:print('interaction matched',ci((boost-initial)[sel]))
