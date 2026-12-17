"""Run the gateway: python -m translation_gateway"""

import logging
import os

import uvicorn

from . import catalogue, config
from .app import create_app

log = logging.getLogger("translation_gateway")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = config.load()
    models = catalogue.load(settings.catalogue)
    for model in models:
        if not os.path.isfile(os.path.join(settings.models_dir, model.id, "model.bin")):
            raise SystemExit(f"{model.id}: no converted model in {settings.models_dir}/{model.id}")
    log.info(
        "models %s; device %s, idle timeout %g s, queue %d, batches of up to %d tokens",
        ", ".join(m.id for m in models),
        settings.device,
        settings.idle_timeout,
        settings.queue_size,
        settings.max_batch_tokens,
    )
    uvicorn.run(create_app(settings, models), host=settings.host, port=settings.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
