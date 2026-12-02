import yaml

def load_config():
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    print('config.py==', load_config())