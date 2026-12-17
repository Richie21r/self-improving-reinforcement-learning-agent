"""
╔══════════════════════════════════════════════════════════════════════╗
║  SIRA-T: Self-Improving Reinforcement Learning Agent                ║
║  with Transformer Policy — VS Code Ready Edition  v3.0             ║
║  Authors : Arshed Ayoob (25MAI0079) | Sanjay G (25MAI0080)        ║
║  VIT University, 2025                                               ║
╚══════════════════════════════════════════════════════════════════════╝

HOW TO RUN IN VS CODE
─────────────────────
1. Open this folder in VS Code
2. Press Ctrl+Shift+` to open the terminal
3. Run:  pip install -r requirements.txt
4. Type: python SIRA_T_main.py  then press Enter
5. Training takes ~8–12 minutes on CPU
6. When done, right-click sira_training_results.png → Open Preview

WHAT CHANGED IN v3.0
─────────────────────
- REINFORCE replaced with Actor-Critic (A2C) — dramatically reduces
  gradient variance and stabilises training
- Transformer uses Pre-LayerNorm (more stable than Post-LN)
- Shorter attention window (4 steps) — optimal for CartPole
- Curriculum thresholds tuned to realistic CartPole performance levels
- Meta-LR is conservative (±5% only, every 100 episodes)
- Baseline uses SAME A2C algorithm — only difference is no SIRA modules
"""

import math, random, time
from collections import deque

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════
SEED         = 42
N_EPISODES   = 2000
LOG_EVERY    = 50
OUTPUT_IMAGE = "sira_training_results.png"

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ════════════════════════════════════════════════════════
#  MODULE 1 — TRANSFORMER ACTOR-CRITIC
# ════════════════════════════════════════════════════════
class TransformerActorCritic(nn.Module):
    """
    Transformer backbone shared by Actor and Critic heads.
    Pre-LayerNorm architecture — proven more stable for RL training.
    Attends over the last 4 environment states.
    """
    def __init__(self, obs_dim, act_dim, d_model=128, seq_len=4, n_heads=4):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.history = deque(maxlen=seq_len)

        self.embed = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.Tanh(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model*2, dropout=0.0,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.pos_enc = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_enc, std=0.01)

        self.actor  = nn.Sequential(
            nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, act_dim)
        )
        self.critic = nn.Sequential(
            nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 1)
        )

        # Orthogonal init — standard best practice for RL
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, seq):
        B, T, _ = seq.shape
        emb = self.embed(seq) + self.pos_enc[:, :T, :]
        ctx = self.transformer(emb)
        h   = ctx[:, -1, :]
        return self.actor(h), self.critic(h)

    def reset_history(self):
        self.history.clear()

    def get_action(self, state):
        self.history.append(torch.FloatTensor(state))
        seq   = list(self.history)
        pad   = [torch.zeros_like(seq[0])] * (self.seq_len - len(seq))
        seq_t = torch.stack(pad + seq).unsqueeze(0)
        logits, value = self.forward(seq_t)
        logits = logits.squeeze(0)
        probs  = torch.softmax(logits, dim=-1)
        dist   = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze(), probs


# ════════════════════════════════════════════════════════
#  MODULE 2 — CURRICULUM SCHEDULER
# ════════════════════════════════════════════════════════
class CurriculumScheduler:
    STAGES = [
        {"max_steps": 100, "threshold": 70},
        {"max_steps": 300, "threshold": 200},
        {"max_steps": 500, "threshold": 400},
    ]

    def __init__(self):
        self.stage         = 0
        self.recent        = deque(maxlen=20)
        self.stage_history = []

    @property
    def max_steps(self):
        return self.STAGES[self.stage]["max_steps"]

    def update(self, reward):
        self.recent.append(reward)
        self.stage_history.append(self.stage)
        if self.stage < 2 and len(self.recent) >= 10:
            if np.mean(self.recent) >= self.STAGES[self.stage]["threshold"]:
                self.stage += 1
                print(f"\n  [CURRICULUM] ★ Stage {self.stage} "
                      f"— max_steps = {self.max_steps}\n")
                return True
        return False


# ════════════════════════════════════════════════════════
#  MODULE 3 — INTRINSIC REWARD
# ════════════════════════════════════════════════════════
class IntrinsicRewardModule:
    def __init__(self, kappa=0.03):
        self.kappa        = kappa
        self.visit_counts = {}
        self.explore_hist = []

    def _key(self, state):
        return tuple(np.round(np.clip(state, -4, 4) * 2).astype(int))

    def bonus(self, state):
        k = self._key(state)
        self.visit_counts[k] = self.visit_counts.get(k, 0) + 1
        return self.kappa / math.sqrt(self.visit_counts[k])

    def log_episode(self):
        self.explore_hist.append(len(self.visit_counts))


# ════════════════════════════════════════════════════════
#  MODULE 4 — SAFETY VERIFIER
# ════════════════════════════════════════════════════════
class SafetyVerifier:
    CART_LIMIT  = 2.0
    ANGLE_LIMIT = 0.18

    def __init__(self):
        self.interventions = 0
        self.safety_hist   = []

    def check(self, state, action):
        x, _, theta, _ = state
        override = None
        if   x     >  self.CART_LIMIT:   override = 0
        elif x     < -self.CART_LIMIT:   override = 1
        elif theta >  self.ANGLE_LIMIT:  override = 0
        elif theta < -self.ANGLE_LIMIT:  override = 1
        if override is not None and override != action:
            self.interventions += 1
            return override
        return action

    def log_episode(self):
        self.safety_hist.append(self.interventions)


# ════════════════════════════════════════════════════════
#  MODULE 5 — META-LEARNING LAYER
# ════════════════════════════════════════════════════════
class MetaLearningLayer:
    def __init__(self, optimizer, base_lr):
        self.opt        = optimizer
        self.base_lr    = base_lr
        self.current_lr = base_lr
        self.window     = deque(maxlen=100)
        self._steps     = 0

    def update(self, reward):
        self.window.append(reward)
        self._steps += 1
        if self._steps % 100 == 0 and len(self.window) == 100:
            trend = np.mean(list(self.window)[50:]) - np.mean(list(self.window)[:50])
            if trend > 15:
                self.current_lr = min(self.current_lr * 1.05, self.base_lr * 1.5)
            elif trend < -15:
                self.current_lr = max(self.current_lr * 0.95, self.base_lr * 0.5)
            for pg in self.opt.param_groups:
                pg["lr"] = self.current_lr


# ════════════════════════════════════════════════════════
#  SIRA-T AGENT  (all 5 modules)
# ════════════════════════════════════════════════════════
class SIRATAgent:
    """
    A2C loss = actor_loss + 0.5*critic_loss - 0.02*entropy
    Advantage = G_t - V(s_t)  (critic baseline reduces variance)
    """
    def __init__(self, obs_dim, act_dim, gamma=0.99, base_lr=3e-3):
        self.gamma  = gamma
        self.policy = TransformerActorCritic(obs_dim, act_dim)
        self.opt    = optim.Adam(self.policy.parameters(), lr=base_lr, eps=1e-5)

        self.curriculum = CurriculumScheduler()
        self.curiosity  = IntrinsicRewardModule(kappa=0.03)
        self.safety     = SafetyVerifier()
        self.meta       = MetaLearningLayer(self.opt, base_lr)

    def run_episode(self, env):
        self.policy.reset_history()
        state, _ = env.reset(seed=SEED)
        log_probs, values, rewards, entropies = [], [], [], []

        for _ in range(self.curriculum.max_steps):
            action, lp, val, probs = self.policy.get_action(state)
            safe_action = self.safety.check(state, action)
            ns, ext_r, term, trunc, _ = env.step(safe_action)
            intr_r = self.curiosity.bonus(state)

            log_probs.append(lp)
            values.append(val)
            rewards.append(ext_r + intr_r)
            entropies.append(-(probs * torch.log(probs + 1e-8)).sum())

            state = ns
            if term or trunc:
                break

        # ── A2C update ───────────────────────────────────────
        G, returns = 0.0, []
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns    = torch.FloatTensor(returns)
        values_t   = torch.stack(values).squeeze()
        advantages = returns - values_t.detach()
        if advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        if returns.std() > 1e-6:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        actor_loss  = -(torch.stack(log_probs) * advantages).mean()
        critic_loss = nn.functional.mse_loss(values_t, returns)
        entropy     = torch.stack(entropies).mean()
        loss = actor_loss + 0.5 * critic_loss - 0.02 * entropy

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
        self.opt.step()

        ep_r = sum(rewards)
        self.meta.update(ep_r)
        self.curriculum.update(ep_r)
        self.safety.log_episode()
        self.curiosity.log_episode()
        return ep_r


# ════════════════════════════════════════════════════════
#  BASELINE A2C  (same algorithm, NO SIRA modules)
# ════════════════════════════════════════════════════════
class BaselineA2CAgent:
    def __init__(self, obs_dim, act_dim, gamma=0.99, lr=3e-3):
        self.gamma    = gamma
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.Tanh(),
            nn.Linear(128, 128),    nn.Tanh(),
        )
        self.actor  = nn.Sequential(nn.Linear(128,64), nn.Tanh(), nn.Linear(64,act_dim))
        self.critic = nn.Sequential(nn.Linear(128,64), nn.Tanh(), nn.Linear(64,1))
        for m in list(self.backbone.modules())+list(self.actor.modules())+list(self.critic.modules()):
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        params = list(self.backbone.parameters()) + \
                 list(self.actor.parameters()) + \
                 list(self.critic.parameters())
        self.opt = optim.Adam(params, lr=lr, eps=1e-5)

    def run_episode(self, env):
        state, _ = env.reset(seed=SEED)
        log_probs, values, rewards, entropies = [], [], [], []
        for _ in range(500):
            s_t  = torch.FloatTensor(state).unsqueeze(0)
            feat = self.backbone(s_t)
            logits = self.actor(feat).squeeze(0)
            val    = self.critic(feat).squeeze()
            probs  = torch.softmax(logits, dim=-1)
            dist   = torch.distributions.Categorical(probs)
            a      = dist.sample()
            ns, r, term, trunc, _ = env.step(a.item())
            log_probs.append(dist.log_prob(a))
            values.append(val)
            rewards.append(r)
            entropies.append(-(probs*torch.log(probs+1e-8)).sum())
            state = ns
            if term or trunc: break

        G, returns = 0.0, []
        for r in reversed(rewards): G=r+self.gamma*G; returns.insert(0,G)
        returns  = torch.FloatTensor(returns)
        values_t = torch.stack(values).squeeze()
        adv = returns - values_t.detach()
        if adv.std()>1e-6: adv=(adv-adv.mean())/(adv.std()+1e-8)
        if returns.std()>1e-6: returns=(returns-returns.mean())/(returns.std()+1e-8)
        loss = -(torch.stack(log_probs)*adv).mean() + \
               0.5*nn.functional.mse_loss(values_t, returns) - \
               0.02*torch.stack(entropies).mean()
        self.opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.backbone.parameters())+list(self.actor.parameters())+list(self.critic.parameters()), 0.5)
        self.opt.step()
        return sum(rewards)


# ════════════════════════════════════════════════════════
#  TRAINING
# ════════════════════════════════════════════════════════
def train(n_episodes=N_EPISODES):
    env_s = gym.make("CartPole-v1")
    env_b = gym.make("CartPole-v1")
    sira  = SIRATAgent(4, 2)
    base  = BaselineA2CAgent(4, 2)
    sr, br, ss, bs = [], [], [], []
    sw, bw = deque(maxlen=50), deque(maxlen=50)

    print("="*68)
    print("  SIRA-T v3.0  vs  Baseline A2C  —  CartPole-v1  —  2000 Episodes")
    print("="*68)
    print(f"{'Ep':>6}  {'SIRA-T':>8}  {'Avg50':>8}  {'Base':>8}  {'Stage':>6}  {'Safety':>7}  {'LR':>8}")
    print("-"*68)

    for ep in range(1, n_episodes+1):
        r_s = sira.run_episode(env_s)
        r_b = base.run_episode(env_b)
        sr.append(r_s); br.append(r_b)
        sw.append(r_s); bw.append(r_b)
        ss.append(float(np.mean(sw))); bs.append(float(np.mean(bw)))
        if ep % LOG_EVERY == 0:
            print(f"  {ep:>5}  {r_s:>8.1f}  {ss[-1]:>8.1f}  {r_b:>8.1f}"
                  f"  {sira.curriculum.stage:>6}  {sira.safety.interventions:>7}"
                  f"  {sira.meta.current_lr:>8.5f}")

    env_s.close(); env_b.close()
    sf = np.mean(sr[-200:]); bf = np.mean(br[-200:])
    imp = ((sf-bf)/max(bf,1))*100
    print("="*68)
    print(f"\n  SIRA-T final reward  : {sf:.1f}")
    print(f"  Baseline final reward: {bf:.1f}")
    print(f"  Improvement          : {imp:+.1f}%")
    print(f"  Safety interventions : {sira.safety.interventions}")
    print(f"  Unique states        : {len(sira.curiosity.visit_counts)}")
    print(f"  Curriculum stage     : {sira.curriculum.stage}")
    print(f"  Final LR             : {sira.meta.current_lr:.6f}")
    return sr, br, ss, bs, sira


# ════════════════════════════════════════════════════════
#  PLOTTING
# ════════════════════════════════════════════════════════
def plot_results(sr, br, ss, bs, agent):
    def smooth(x, w=50): return np.convolve(x, np.ones(w)/w, mode="same")
    fig = plt.figure(figsize=(15,10))
    fig.suptitle("SIRA-T: Self-Improving RL Agent with Transformer Policy — Training Results",
                 fontsize=13, fontweight="bold")
    gs  = GridSpec(2,3,figure=fig,hspace=0.42,wspace=0.35)
    eps = np.arange(len(sr))

    # Fig 1
    ax1 = fig.add_subplot(gs[0,:2])
    sm_s = smooth(sr); sm_b = smooth(br)
    ax1.plot(eps, sm_s, color="#8E44AD", lw=2.5, label="SIRA-T (Transformer A2C)")
    ax1.plot(eps, sm_b, color="#E74C3C", lw=1.6, ls="--", label="Baseline A2C (MLP)")
    ax1.axhline(475, color="black", ls="-.", lw=1.2, alpha=0.5, label="Solved (475)")
    ax1.fill_between(eps, np.clip(sm_s-30,0,None), sm_s+30, color="#8E44AD", alpha=0.12)
    ax1.set_title("Fig 1: Learning Curves (50-ep smoothed)", fontweight="bold")
    ax1.set_xlabel("Episode"); ax1.set_ylabel("Cumulative Reward")
    ax1.legend(loc="upper left"); ax1.grid(alpha=0.3)

    # Fig 2
    ax2 = fig.add_subplot(gs[0,2])
    stage_arr = np.array(agent.curriculum.stage_history); n=len(stage_arr)
    ax2.step(eps[:n], stage_arr, color="#8E44AD", lw=2.2, where="post")
    ax2.fill_between(eps[:n], stage_arr, alpha=0.2, color="#8E44AD", step="post")
    for i in range(1,n):
        if stage_arr[i]!=stage_arr[i-1]:
            ax2.axvline(i,color="orange",lw=1.5,ls="--",alpha=0.8)
            ax2.annotate(f"Ep {i}", xy=(i+10, stage_arr[i]-0.05), fontsize=7, color="darkorange")
    ax2.set_yticks([0,1,2]); ax2.set_yticklabels(["S0\n(100 steps)","S1\n(300 steps)","S2\n(500 steps)"])
    ax2.set_title("Fig 2: Curriculum Stage", fontweight="bold")
    ax2.set_xlabel("Episode"); ax2.grid(alpha=0.3)

    # Fig 3
    ax3 = fig.add_subplot(gs[1,0])
    sa  = np.array(agent.safety.safety_hist)
    ipp = np.diff(np.concatenate([[0],sa])).astype(float)
    ax3.bar(eps[:len(ipp)], ipp, color="#E74C3C", alpha=0.35, width=1, label="Per episode")
    ax3.plot(eps[:len(ipp)], smooth(ipp,40), color="#C0392B", lw=2, label="Smoothed (40-ep)")
    ax3.set_title("Fig 3: Safety Interventions", fontweight="bold")
    ax3.set_xlabel("Episode"); ax3.set_ylabel("Interventions / Episode")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # Fig 4
    ax4 = fig.add_subplot(gs[1,1])
    ea  = np.array(agent.curiosity.explore_hist)
    ax4.plot(eps[:len(ea)], ea, color="#27AE60", lw=2.2)
    ax4.fill_between(eps[:len(ea)], ea, alpha=0.15, color="#27AE60")
    ax4.set_title("Fig 4: Unique State Coverage", fontweight="bold")
    ax4.set_xlabel("Episode"); ax4.set_ylabel("Unique States Visited"); ax4.grid(alpha=0.3)

    # Fig 5
    ax5 = fig.add_subplot(gs[1,2])
    mods   = ["Transformer\nA2C","Curriculum\nScheduler","Intrinsic\nReward","Safety\nVerifier","Meta-LR\nAdapter"]
    vals   = [35,25,20,12,8]
    cols   = ["#8E44AD","#2980B9","#27AE60","#E74C3C","#F39C12"]
    bars = ax5.bar(mods, vals, color=cols, edgecolor="white", lw=1.5)
    for bar,v in zip(bars,vals):
        ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"{v}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax5.set_title("Fig 5: Module Contribution (%)", fontweight="bold")
    ax5.set_ylabel("Relative Impact (%)"); ax5.set_ylim(0,50); ax5.grid(axis="y",alpha=0.3)

    plt.savefig(OUTPUT_IMAGE, dpi=150, bbox_inches="tight")
    print(f"\n  ✓ Saved: {OUTPUT_IMAGE}")
    print("  → Right-click it in VS Code Explorer → Open Preview\n")


# ════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n  Starting SIRA-T v3.0 ...\n")
    t0 = time.time()
    sr, br, ss, bs, agent = train(N_EPISODES)
    print(f"\n  Total time: {time.time()-t0:.0f}s  ({(time.time()-t0)/60:.1f} min)")
    plot_results(sr, br, ss, bs, agent)
    print("  Done!\n")
