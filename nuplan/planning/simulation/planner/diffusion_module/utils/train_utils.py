import json


def openjson(path):
    with open(path, 'r') as f:
        return json.load(f)
