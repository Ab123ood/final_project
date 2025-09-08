from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, Tuple

import numpy as np
import torch


class ModelInterface(ABC):
    """
    واجهة موحدة للنماذج المختلفة في النظام.
    
    توفر هذه الواجهة مجموعة من الطرق القياسية التي يجب أن تنفذها جميع النماذج،
    مما يسهل استبدال النماذج وتعديلها دون التأثير على بقية النظام.
    """
    
    @abstractmethod
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        تهيئة النموذج.
        
        Args:
            config: قاموس التكوين الذي يحتوي على معلمات النموذج.
                   إذا كانت None، يتم التحميل من ملف التكوين الافتراضي.
        """
        pass
    
    @abstractmethod
    def build(self, input_dim: int) -> None:
        """
        بناء النموذج.
        
        Args:
            input_dim: أبعاد البيانات المدخلة
        """
        pass
    
    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None, **kwargs) -> Dict[str, Any]:
        """
        تدريب النموذج.
        
        Args:
            X_train: بيانات التدريب
            y_train: تسميات التدريب (اختياري لبعض النماذج غير الموجهة)
            **kwargs: معلمات إضافية خاصة بالنموذج
            
        Returns:
            قاموس يحتوي على سجل التدريب
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        التنبؤ باستخدام النموذج.
        
        Args:
            X: بيانات الإدخال للتنبؤ
            
        Returns:
            التنبؤات
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """
        حفظ النموذج إلى المسار المحدد.
        
        Args:
            path: مسار الحفظ
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """
        تحميل النموذج من المسار المحدد.
        
        Args:
            path: مسار التحميل
        """
        pass
    
    @abstractmethod
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        تقييم النموذج.
        
        Args:
            X_test: بيانات الاختبار
            y_test: تسميات الاختبار
            
        Returns:
            قاموس يحتوي على مقاييس التقييم
        """
        pass
    
    @abstractmethod
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        استخراج الميزات من البيانات باستخدام النموذج.
        
        Args:
            X: بيانات الإدخال
            
        Returns:
            الميزات المستخرجة
        """
        pass