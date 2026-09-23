import wandb, math
run = wandb.init(entity="hasegawa01-allegheny-college",
                 project="soap-cbs", group="setup-test",
                 name="mac_test", config={"optimizer": "none", "batch": 0})
for step in range(100):
    wandb.log({"train/loss": math.exp(-step / 30), "tokens": step * 1000}, step=step)
run.finish()
