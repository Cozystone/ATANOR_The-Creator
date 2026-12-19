from grow import Life,torch,models,verify,np,dst,sys
@torch.no_grad()
def run(seed):
    verify()
    net=next(models())[2]
    for mode in ('original','soma','fatigue','flat','learn','miswire'):
        s=Life(512,seed,net,mode)
        z=s.segment(384)
        s.w.pool.shutdown()
        print(mode,z.sum(0)[:5],z[:,10:12].sum(),flush=True)
        np.savez_compressed(dst/f'soma{seed}_{mode}.npz',rows=z)
        del s
if __name__=='__main__':run(int(sys.argv[1]))
