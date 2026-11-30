from tdc.multi_pred import DTI

data = DTI(name="DAVIS")
splits = data.get_split()

for name, df in splits.items():
    print(name, df.shape)
    df.to_csv(f"davis_{name}.csv", index=False)