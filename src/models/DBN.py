from tqdm import tqdm
import logging
import yaml
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset 
import torch.optim as optim
import sys

# تكوين السجلات
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# إضافة المسار الجذري للمشروع إلى مسار بايثون
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.RBM import RBM

def load_dbn_config():
    """تحميل إعدادات DBN من ملف التكوين"""
    config_path = os.path.join(project_root, '..', 'config', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    return config['model']['dbn']


class DBN(nn.Module):
    """This class implements a Deep Belief Networks."""

    def __init__(
        self,
        n_visible=None,
        n_hidden=None,
        n_classes=None,
        learning_rate=None,
        momentum=None,
        decay=None,
        batch_size=None,
        num_epochs=None,
        k=None,
        device=None,
    ):
        """
        تهيئة شبكة DBN.

        المعلمات:
            n_visible (int, optional): عدد الوحدات المرئية.
            n_hidden (tuple): عدد الوحدات المخفية لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            n_classes (int, optional): عدد الفئات المخرجة.
            learning_rate (tuple): معدل التعلم لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            momentum (tuple): الزخم لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            decay (tuple): تناقص الأوزان لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            batch_size (tuple): حجم الدفعة لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            num_epochs (tuple): عدد العصور لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            k (tuple): عدد عينات جيبس لكل طبقة (إذا كانت None، سيتم قراءتها من ملف التكوين)
            device (str): الجهاز المستخدم (cpu/cuda) (إذا كانت None، سيتم قراءتها من ملف التكوين)
        """
        super(DBN, self).__init__()

        # تحميل الإعدادات من ملف التكوين
        config = load_dbn_config()
        
        # --- الجزء المُعدَّل: جعل تحديد المعلمات أكثر قوة واتساقًا ---
        # الأولوية: المعامل الممرر > ملف التكوين > القيمة الافتراضية
        self.n_visible = n_visible if n_visible is not None else config.get('n_visible', 34)
        self.n_classes = n_classes if n_classes is not None else config.get('n_classes', 20)
        self.n_hidden = n_hidden if n_hidden is not None else config['n_hidden']
        self.lr = learning_rate if learning_rate is not None else config['learning_rate']
        self.momentum = momentum if momentum is not None else config['momentum']
        self.decay = decay if decay is not None else config['decay']
        self.batch_size = batch_size if batch_size is not None else config['batch_size']
        self.num_epochs = num_epochs if num_epochs is not None else config['num_epochs']
        # Final supervised training hyperparameters (used in train_model)
        self.num_epochs_fin = config.get('num_epochs_fin', 30)
        self.batch_size_fin = config.get('batch_size_fin', 64)
        self.k = k if k is not None else config['k']
        self.device = device if device is not None else config['device']

        # التحقق من توفر GPU
        if self.device == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA غير متوفر. سيتم استخدام المعالج CPU.")
            self.device = "cpu"

        self.n_layers = len(self.n_hidden)
        self.models = []

        # إنشاء نماذج RBM
        for i in range(self.n_layers):
            n_input = self.n_visible if i == 0 else self.n_hidden[i - 1]
            
            rbm = RBM(
                n_visible=n_input,
                n_hidden=self.n_hidden[i],
                learning_rate=self.lr[i],
                momentum=self.momentum[i],
                decay=self.decay[i],
                batch_size=self.batch_size[i],
                num_epochs=self.num_epochs[i],
                k=self.k[i],
                device=self.device,
            )
            self.models.append(rbm)

        # إنشاء الطبقة المتصلة بالكامل في أعلى النموذج
        self.fc = nn.Linear(self.n_hidden[-1], self.n_classes).to(self.device)
        
        # Move all models to the correct device
        for model in self.models:
            model.to(self.device)

    def reconstruct(self, data_loader):
        """Reconstructs batches of new input_data.

        Parameters
        ----------
            dataset (torch.utils.data.Dataset): A Dataset object containing the training data.

        Returns
        -------
            Reconstruction error and visible probabilities, i.e., P(v|h).
        """

        # Resetting MSE to zero
        mse = 0

        # Defining the batch size as the amount of input_data in the dataset
        batch_size = len(data_loader.dataset)

        # For every batch
        for input_data, _ in tqdm(data_loader):
            # Applying the initial hidden probabilities as the input_data
            hidden_probs = input_data
            # For every possible model (RBM)
            for model in self.models:
                # Flattening the hidden probabilities
                hidden_probs = hidden_probs.reshape(batch_size, model.n_visible)

                # Performing a hidden layer sampling
                hidden_probs, _ = model.sample_hidden(hidden_probs)

            # Applying the initial visible probabilities as the hidden probabilities
            visible_probs = hidden_probs

            # For every possible model (RBM)
            for model in reversed(self.models):
                # Flattening the visible probabilities
                visible_probs = visible_probs.reshape(batch_size, model.n_hidden)

                # Performing a visible layer sampling
                visible_probs, visible_states = model.sample_visible(visible_probs)

            # Calculating current's batch reconstruction MSE
            batch_mse = torch.div(
                torch.sum(torch.pow(input_data - visible_states, 2)), batch_size
            )

            # Summing up to reconstruction's MSE
            mse += batch_mse

        # Normalizing the MSE with the number of batches
        mse /= len(data_loader)

        return mse, visible_probs

    def to(self, device):
        """Move model to device and keep self.device in sync, including RBM submodules.

        Args:
            device: torch.device or string ('cpu'/'cuda')

        Returns:
            self
        """
        # Normalize device argument
        torch_device = torch.device(device) if not isinstance(device, torch.device) else device
        target_type = torch_device.type  # 'cpu' or 'cuda'

        # Move registered parameters/buffers
        super(DBN, self).to(torch_device)

        # Explicitly move RBM submodules stored in a plain list
        for m in self.models:
            m.to(torch_device)

        # Ensure fc is on target device
        self.fc.to(torch_device)

        # Keep our string device flag consistent
        self.device = target_type
        return self

    def forward(self, x):
        """Performs a forward pass over the data.

        Parameters
        ----------
            x (torch.Tensor): An input tensor for computing the forward pass.

        Returns
        -------
            A tensor containing the DBN's outputs.
        """
        # Ensure input is on the correct device
        if not x.is_cuda and self.device == 'cuda':
            x = x.cuda()
        elif x.is_cuda and self.device == 'cpu':
            x = x.cpu()

        # For every possible model, calculates the outputs of current model
        for model in self.models:
            x = model(x)

        # Calculating the fully-connected outputs
        # Ensure x is on the same device as fc parameters
        x = x.to(self.fc.weight.device)
        out = self.fc(x)
        return out

    def save_model(self, filepath):
            """
            Save the DBN model to a file using state_dict.
            
            Args:
                filepath (str): Path to save the model
            """
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            # --- الجزء المُعدَّل ---
            # حفظ قاموس يحتوي على الإعدادات وحالة النموذج
            torch.save({
                'n_visible': self.n_visible,
                'n_hidden': self.n_hidden,
                'n_classes': self.n_classes,
                'lr': self.lr,
                'momentum': self.momentum,
                'decay': self.decay,
                'batch_size': self.batch_size,
                'num_epochs': self.num_epochs,
                'k': self.k,
                'device': self.device,
                'models_state_dict': [model.state_dict() for model in self.models],
                'fc_state_dict': self.fc.state_dict()
            }, filepath)
            
            logging.info(f"Model saved to {filepath}")
    @classmethod
    def load_model(cls, filepath, device=None):
        """
        Load a DBN model from a file.
        
        Args:
            filepath (str): Path to the saved model
            device (str, optional): Device to load the model on ('cpu' or 'cuda')
            
        Returns:
            DBN: Loaded DBN instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # --- الجزء المُعدَّل ---
        # تحديد الجهاز إذا لم يتم توفيره
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
        # تحميل القاموس المحفوظ
        checkpoint = torch.load(filepath, map_location=device)
        
        # إنشاء نسخة جديدة من النموذج باستخدام الإعدادات المحفوظة
        model = cls(
            n_visible=checkpoint['n_visible'],
            n_hidden=checkpoint['n_hidden'],
            n_classes=checkpoint['n_classes'],
            learning_rate=checkpoint['lr'],
            momentum=checkpoint['momentum'],
            decay=checkpoint['decay'],
            batch_size=checkpoint['batch_size'],
            num_epochs=checkpoint['num_epochs'],
            k=checkpoint['k'],
            device=device
        )
        
        # تحميل أوزان النماذج الفرعية (RBMs)
        for i, model_state in enumerate(checkpoint['models_state_dict']):
            model.models[i].load_state_dict(model_state)
        
        # تحميل أوزان الطبقة المتصلة بالكامل
        model.fc.load_state_dict(checkpoint['fc_state_dict'])
        
        # نقل النموذج إلى الجهاز الصحيح ووضعه في وضع التقييم
        model.to(device)
        model.eval()
        
        logging.info(f"Model loaded from {filepath}")
        return model
            


    def fit(self, x, y):
        """Fits a new DBN model.

        Parameters
        ----------
            x: Input features
            y: Target labels

        Returns
        -------
            MSE (mean squared error) and log pseudo-likelihood from the training step.
        """
        X_train_tensor = torch.tensor(x, dtype=torch.float32)
        y_train_tensor = torch.tensor(y, dtype=torch.long)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        # Use the first layer's configured batch size for the initial dataloader
        initial_bs = self.batch_size[0] if isinstance(self.batch_size, (list, tuple)) else int(self.batch_size)
        train_loader = DataLoader(train_dataset, batch_size=initial_bs, shuffle=True)
        # Ensure logging is properly configured
        logging.basicConfig(level=logging.INFO, 
                          format='%(asctime)s - %(levelname)s - %(message)s',
                          force=True)  # force=True to override any existing handlers
        
        # Initializing MSE and pseudo-likelihood as lists
        mse, pl = [], []

        # Initializing the dataset's variables
        input_data_loader = train_loader
        input_data = train_loader.dataset.tensors[0]

        # For every possible model (RBM)
        for i, model in enumerate(self.models):
            logging.info(f"[Layer {i}] batch size = {model.batch_size}, num_batches = {len(input_data_loader)}")
            
            # Configure logging for the RBM model
            model_logger = logging.getLogger()
            model_logger.setLevel(logging.INFO)
            
            # Fits the RBM
            model_mse, model_pl = model.fit(input_data_loader)

            # Performs a forward pass over the input_data to get their probabilities
            input_data, _ = model.sample_hidden(input_data.float())

            # Detaches the variable from the computing graph
            input_data = input_data.detach()

            # Create new dataloader
            tensor_x = input_data.type(torch.FloatTensor)
            tensor_y = input_data.type(torch.FloatTensor)

            dataset = torch.utils.data.TensorDataset(tensor_x, tensor_y)
            # For each subsequent layer, use that layer's configured batch size
            layer_bs = self.batch_size[i] if isinstance(self.batch_size, (list, tuple)) else int(self.batch_size)
            input_data_loader = torch.utils.data.DataLoader(
                dataset=dataset, batch_size=layer_bs, shuffle=True
            )
            print(
                f"[Layer {i}] batch size = {self.batch_size[i]}, num_batches = {len(input_data_loader)}"
            )

            # Appending the metrics
            mse.append(model_mse)
            pl.append(model_pl)

        return mse, pl
    def train_model(
        self,
        criterion: torch.nn.Module,
        X_train,
        y_train,
        X_val,
        y_val,
        num_epochs: int,
    ):
        """Train the DBN network (دمج دالة train)."""
    

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long)
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        # Use configured final batch size for supervised training
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size_fin, shuffle=True)

        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        valid_loader = DataLoader(val_dataset, batch_size=self.batch_size_fin, shuffle=True)

        optimizer = [optim.Adam(m.parameters(), lr=0.001) for m in self.models]
        optimizer.append(optim.Adam(self.fc.parameters(), lr=0.001))
        self.to(self.device)

        history = {
            "train": {"total": 0, "loss": [], "accuracy": [], "output_pred": [], "output_true": []},
            "valid": {"total": 0, "loss": [], "accuracy": [], "output_pred": [], "output_true": []},
        }

        for epoch in range(1, num_epochs + 1):
            ########################################
            ##             TRAIN LOOP             ##
            ########################################
            self.train()
            train_loss = 0.0
            train_steps = 0
            train_total = 0
            train_correct = 0
            train_output_pred = []
            train_output_true = []

            logging.info(f"Epoch {epoch}/{num_epochs}:")
            for inputs, labels in tqdm(train_loader):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                if labels.dim() > 1:
                    labels = labels.squeeze(1)

                for opt in optimizer:
                    opt.zero_grad()

                outputs = self(inputs)
                loss = criterion(outputs, labels)
                loss.backward()

                for opt in optimizer:
                    opt.step()

                train_loss += loss.cpu().item()
                train_steps += 1

                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

                train_output_pred += outputs.argmax(1).cpu().tolist()
                train_output_true += labels.tolist()

            ########################################
            ##             VALID LOOP             ##
            ########################################
            self.eval()
            val_loss = 0.0
            val_steps = 0
            val_total = 0
            val_correct = 0
            val_output_pred = []
            val_output_true = []

            with torch.no_grad():
                for inputs, labels in valid_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self(inputs)
                    loss = criterion(outputs, labels)

                    val_loss += loss.cpu().numpy()
                    val_steps += 1

                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()

                    val_output_pred += outputs.argmax(1).cpu().tolist()
                    val_output_true += labels.tolist()

            history["train"]["total"] = train_total
            history["train"]["loss"].append(train_loss / train_steps)
            history["train"]["accuracy"].append(train_correct / train_total)
            history["train"]["output_pred"] = train_output_pred
            history["train"]["output_true"] = train_output_true

            history["valid"]["total"] = val_total
            history["valid"]["loss"].append(val_loss / val_steps)
            history["valid"]["accuracy"].append(val_correct / val_total)
            history["valid"]["output_pred"] = val_output_pred
            history["valid"]["output_true"] = val_output_true

            logging.info(
                f"loss: {train_loss / train_steps} - acc: {train_correct / train_total} - val_loss: {val_loss / val_steps} - val_acc: {val_correct / val_total}"
            )

        logging.info("Finished Training")
        return history

    def predict(
        self,
        X_test,
        batch_size: int = 64,
    ):
        """Return only predictions for given X_test."""
        device = torch.device(self.device)

        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        test_dataset = TensorDataset(X_test_tensor, torch.zeros(len(X_test_tensor)))  # labels وهمية
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        self.eval()
        predictions = []

        with torch.no_grad():
            for inputs, _ in tqdm(test_loader):
                inputs = inputs.to(self.device)
                outputs = self(inputs)
                preds = outputs.argmax(1).cpu().tolist()
                predictions.extend(preds)

        return predictions
