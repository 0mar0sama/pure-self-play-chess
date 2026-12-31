import json,random,sys,time
sys.path.insert(0,'src')
import torch
from azchess.generation import train_generation
from azchess.replay import ReplayBuffer
from azchess.train import load_checkpoint
model,ckpt=load_checkpoint('checkpoints/checkpoint-001400.pt',device='cpu')
c=model.config
c.simulations=64;c.max_plies=256;c.batch_size=512;c.temperature=1.0;c.temperature_plies=30
c.dirichlet_alpha=0.3;c.dirichlet_fraction=0.25;c.learning_rate=0.001;c.random_opening_plies=8;c.draw_contempt=0.1
opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=c.weight_decay)
if ckpt.get('optimizer_state_dict'):
    opt.load_state_dict(ckpt['optimizer_state_dict'])
    for g in opt.param_groups:g['lr']=0.001
replay=ReplayBuffer(200000);rng=random.Random(42)
gen=int(ckpt.get('generation',20));played=int(ckpt.get('games_played',1400))
for target in range(1425,1601,25):
    gen+=1;start=time.time()
    print(f"\n=== CHUNK {played}->{target} (200 train steps) ===",flush=True)
    m=train_generation(model,opt,replay,c,games=25,parallel_games=25,train_steps=200,generation=gen,games_played_before=played,checkpoint_path=f'checkpoints/checkpoint-{target:06d}.pt',metrics_path=f'checkpoints/checkpoint-{target:06d}.json',device='cpu',rng=rng)
    played=target
    print(f"CHUNK-DONE {target} decisive={m['decisive_rate']:.0%} loss={m['loss']:.3f} value={m['value_loss']:.3f} positions={m['positions']} replay={m['replay_size']} seconds={time.time()-start:.0f}",flush=True)
print("ALL-DONE 1600",flush=True)
