"""Resolve a frozen role binding into an explicitly installed adapter."""

from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager

from auto_clip.config import (
    ConfigError,
    ConfigSnapshot,
    ModelProfile,
    ModelRole,
    ProviderConnection,
    ProviderType,
    resolve_profile,
    validate_role,
)
from auto_clip.providers.base import ASRBackend, MultimodalBackend

BackendFactory = Callable[[ProviderConnection, ModelProfile], ASRBackend | MultimodalBackend]


class AdapterNotInstalledError(RuntimeError):
    """A valid connection was selected, but its real adapter is not installed."""


class ProviderRegistry:
    def __init__(
        self,
        snapshot: ConfigSnapshot,
        factories: Mapping[ProviderType, BackendFactory] | None = None,
    ):
        self.snapshot = snapshot
        # None installs built-ins; an explicit empty mapping disables all adapters.
        self._factories = None if factories is None else dict(factories)
        self._backends: dict[str, ASRBackend | MultimodalBackend] = {}

    def resolve(self, profile: ModelProfile, role: ModelRole) -> ASRBackend | MultimodalBackend:
        selected = resolve_profile(self.snapshot, role)
        if selected != profile:
            raise ConfigError(f"roles.{role}: supplied profile differs from frozen role binding")
        connection = self.snapshot.config.providers[profile.provider]
        validate_role(connection, profile, role)
        if self._factories is None:
            if profile.provider not in self._backends:
                if connection.type == "deepgram":
                    from auto_clip.providers.deepgram import DeepgramBackend

                    backend = DeepgramBackend(connection)
                elif connection.type == "gemini":
                    from auto_clip.providers.gemini import GeminiBackend

                    backend = GeminiBackend(connection)
                elif connection.type == "bailian":
                    from auto_clip.providers.bailian import BailianBackend

                    backend = BailianBackend(connection)
                else:
                    from auto_clip.providers.local_whisper import LocalWhisperBackend

                    backend = LocalWhisperBackend(connection)
                self._backends[profile.provider] = backend
            return self._backends[profile.provider]
        factory = self._factories.get(connection.type)
        if factory is None:
            raise AdapterNotInstalledError(
                f"roles.{role}: {connection.type} network adapter is not installed"
            )
        return factory(connection, profile)

    async def aclose(self) -> None:
        """Release clients owned by the built-in registry; injected factories own their resources."""
        for backend in self._backends.values():
            if hasattr(backend, "aclose"):
                await backend.aclose()
            else:
                await backend.http.aclose()
        self._backends.clear()


class ProviderRegistryPool:
    """Share a snapshot's ASR workers and HTTP limits among overlapping queue jobs."""

    def __init__(self, factory: Callable[[ConfigSnapshot], ProviderRegistry] = ProviderRegistry):
        self._factory = factory
        self._registries: dict[str, tuple[ProviderRegistry, int]] = {}

    @asynccontextmanager
    async def use(self, snapshot: ConfigSnapshot):
        # A prompt choice must not create a second ASR pool or HTTP concurrency budget.
        key = snapshot.with_editing_strategy("original").sha256
        if key in self._registries:
            registry, users = self._registries[key]
        else:
            registry, users = self._factory(snapshot), 0
        self._registries[key] = registry, users + 1
        try:
            yield registry
        finally:
            _, users = self._registries[key]
            if users == 1:
                del self._registries[key]
                await registry.aclose()
            else:
                self._registries[key] = registry, users - 1
