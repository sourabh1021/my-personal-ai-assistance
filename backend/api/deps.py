"""FastAPI dependency providers."""

from typing import Annotated

from fastapi import Depends, Request

from container import AppContainer


def get_container(request: Request) -> AppContainer:
    """Retrieve initialized AppContainer from FastAPI state."""
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]
