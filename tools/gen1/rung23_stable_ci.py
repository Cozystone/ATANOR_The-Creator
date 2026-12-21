from rung23_stats import *
def compare():
    out={}
    for i in (6,7):
        for law in ('color','mirror'):
            a=read(f'b{i}_{law}')[:,:,:,1].mean(0)
            for j in (0,2,4,-1):
                b=a[:,j:j+1] if j>=0 else np.full((2048,1),.5)
                out[f'{i}_{law}_{j}']=report('B',a[:,1:2],b)
        out[str(i)]=report('color',read(f'stable_{i}on'),read('stable_home'))
    for k,v in out.items():print(k,v['delta'].flatten(),v['interval'].flatten())
    (dst/'rung23_stable.json').write_text(json.dumps(out,default=lambda x:x.tolist(),indent=2,allow_nan=False))
if __name__=='__main__':compare()
