# Extra CA certificates for the image

Behind a corporate proxy that inspects TLS, the model downloads during `docker build` and the calls to OpenRouter
from the container fail with a certificate error: the proxy's root CA is in the Windows store, not in the image.

Put the proxy's root CA here as a PEM file with the `.crt` extension (for example `corporate-root.crt`) and build
again: the Dockerfile copies this folder to `/usr/local/share/ca-certificates/` and runs `update-ca-certificates`.

`*.crt` files here are git-ignored: they belong to your network, not to the project.
