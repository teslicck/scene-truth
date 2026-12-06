import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .pipeline import make_submission, train_model


if __name__ == "__main__":
    make_submission(train_model())
