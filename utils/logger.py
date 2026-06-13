"""
Underwater Project Training Logger
"""
import os, datetime, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class ExperimentLogger:
    def __init__(self, name, cfg, base_dir=None, notes=""):
        now = datetime.datetime.now()
        self.ds = now.strftime("%Y-%m-%d_%H-%M-%S")
        self.bd = base_dir or getattr(cfg, "RESULTS_DIR", "results")
        self.ed = os.path.join(self.bd, f"{self.ds}_{name}")
        os.makedirs(self.ed, exist_ok=True)
        # Config snapshot
        with open(os.path.join(self.ed, "config.txt"), "w", encoding="utf-8") as f:
            for k in sorted([k for k in dir(cfg) if k.isupper() and not k.startswith("_")]):
                f.write(f"{k} = {getattr(cfg, k)}\n")
        # Metrics
        self.it, self.ls, self.lr, self.tm = [], [], [], []
        self.t0 = time.time()
        self._readme(notes)
        # Key findings tracking
        self._findings = []
        print(f"[Logger] {self.ed}")

    def _readme(self, notes):
        with open(os.path.join(self.ed, "README.txt"), "w", encoding="utf-8") as f:
            f.write(f"Underwater Training Log\nTime: {self.ds}\nNotes: {notes}\n")

    def log(self, it, loss, lr):
        self.it.append(it); self.ls.append(loss)
        self.lr.append(lr); self.tm.append(time.time() - self.t0)

    def plot(self):
        if len(self.it) < 2: return
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        a1.plot(self.it, self.ls, "b-", lw=1)
        a1.set_ylabel("Loss"); a1.set_title(f"Training Loss ({self.ds})")
        a1.grid(True, alpha=0.3)
        a2.plot(self.it, self.lr, "g-", lw=1)
        a2.set_xlabel("Iter"); a2.set_ylabel("LR"); a2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.ed, "training_curve.png"), dpi=150)
        plt.close()

    def csv(self):
        p = os.path.join(self.ed, "training_log.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("iter,loss,lr,time_sec\n")
            for i in range(len(self.it)):
                f.write(f"{self.it[i]},{self.ls[i]},{self.lr[i]},{self.tm[i]:.1f}\n")

    def report(self, extra=None):
        p = os.path.join(self.ed, "report.txt")
        with open(p, "w", encoding="utf-8") as f:
            f.write(f"Duration: {time.time()-self.t0:.0f}s\nSteps: {len(self.it)}\n")
            if self.ls:
                f.write(f"Init Loss: {self.ls[0]:.4f}\nFinal Loss: {self.ls[-1]:.4f}\n")
            if extra:
                for k, v in extra.items(): f.write(f"{k}: {v}\n")

    def add_finding(self, title, detail):
        """Log a key finding / insight for future review.
        Args:
            title: Short label (e.g. "Distribution Alignment Critical")
            detail: Multi-line explanation of the finding
        """
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        self._findings.append((timestamp, title, detail))
        # Persist immediately
        p = os.path.join(self.ed, "findings.txt")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"\n[{timestamp}] {title}\n")
            f.write(f"{'='*60}\n")
            f.write(f"{detail}\n")
            f.write(f"{'='*60}\n")

    def get_dir(self):
        return self.ed
