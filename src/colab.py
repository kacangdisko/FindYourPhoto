from . import config


def mount_drive() -> config.Paths:
    from google.colab import drive

    drive.mount("/content/drive")
    return config.DRIVE.make_dirs()
