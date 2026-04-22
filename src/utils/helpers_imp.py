def load_ts_file(filepath):
    """
    Reads a UCR/UEA .ts file.

    Expected format:
    - header lines begin with @
    - data lines are:
      (c1 values):(c2 values):...:label

    Returns:
        X: list of samples, each sample is a list of channels
           with shape (C, L) after stacking.
        y: list of integer labels
    """
    X = []
    y = []
    reading_data = False
    label_set = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith("@classLabel"):
                label_set = line.split()[2:]
                continue

            if line.startswith("@data"):
                reading_data = True
                continue

            if not reading_data:
                continue

            parts = line.split(":")
            dims = []

            for part in parts[:-1]:
                part = part.strip("()")
                dims.append([float(x) for x in part.split(",")])

            label = parts[-1].strip()

            if label not in label_set:
                continue

            label_index = label_set.index(label)
            X.append(dims)
            y.append(label_index)

    return X, y