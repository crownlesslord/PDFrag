from abc import ABC, abstractmethod

class BaseEnricher(ABC):
    @abstractmethod
    def enrich(self, data: any, **kwargs) -> any:
        """Enriches the given data with metadata."""
        pass
