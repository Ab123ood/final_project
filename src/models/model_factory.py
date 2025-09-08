from typing import Dict, Any, Optional, Union, List

from .model_interface import ModelInterface
from .autoencoder import Autoencoder
from .DBN import DBN
from .som_model import SOMModel
from .hybrid_model import HybridModel

class ModelFactory:
    """
    مصنع النماذج لإنشاء نماذج مختلفة تنفذ واجهة ModelInterface.
    
    يسمح هذا المصنع بإنشاء نماذج مختلفة بطريقة موحدة، مما يسهل
    استبدال النماذج أو تعديلها دون التأثير على بقية النظام.
    """
    
    @staticmethod
    def create_model(model_type: str, config: Optional[Dict[str, Any]] = None) -> ModelInterface:
        """
        إنشاء نموذج من النوع المحدد.
        
        Args:
            model_type: نوع النموذج المراد إنشاؤه ('autoencoder', 'dbn', 'som', 'hybrid')
            config: قاموس التكوين الذي يحتوي على معلمات النموذج
            
        Returns:
            نموذج يتبع واجهة ModelInterface
            
        Raises:
            ValueError: إذا كان نوع النموذج غير معروف
        """
        if model_type.lower() == 'autoencoder':
            return Autoencoder(config)
        elif model_type.lower() == 'dbn':
            return DBN(config)
        elif model_type.lower() == 'som':
            return SOMModel(config)
        elif model_type.lower() == 'hybrid':
            return HybridModel(config)
        else:
            raise ValueError(f"نوع النموذج غير معروف: {model_type}")
    
    @staticmethod
    def get_available_models() -> List[str]:
        """
        الحصول على قائمة بأنواع النماذج المتاحة.
        
        Returns:
            قائمة بأنواع النماذج المتاحة
        """
        return ['autoencoder', 'dbn', 'som', 'hybrid']