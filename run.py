import os

import uvicorn

from parley.server import create_app

app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PARLEY_PORT", "8500"))
    uvicorn.run(app, host="127.0.0.1", port=port)
