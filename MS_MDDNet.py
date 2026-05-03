import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class MS_MDDNet(nn.Module):
    def __init__(self, num_classes=2):
        super(MS_MDDNet, self).__init__()
        
        # ==========================================
        # F_pre: Spatial Information Integration
        # ==========================================
        # Input shape expected: (Batch, 1, 32, 500) -> 32 channels, 500 temporal samples
        # Splits into 16 Left and 16 Right channels
        self.sconv_r = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(16, 1))
        self.sconv_l = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(16, 1))
        # Parameter count check: (16*1 + 1)*1 = 17 for both. Total Fpre = 34.
        
        # ==========================================
        # F_s: Spatial Analysis
        # ==========================================
        self.fs_sconv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=(2, 1))
        self.fs_gn = nn.GroupNorm(num_groups=8, num_channels=8)
        self.fs_relu = nn.ReLU()
        # Parameter count check: Conv=(2*1+1)*8=24. GN=16. Total = 40.
        
        # ==========================================
        # F_MS: Multiscale Analysis
        # ==========================================
        # S1=125, S2=62, S3=31. Depth=2 (out_channels = 8 * 2 = 16)
        self.dtconv_s1 = nn.Conv2d(8, 16, kernel_size=(1, 125), groups=8, padding='same')
        self.bn_s1 = nn.GroupNorm(num_groups=4, num_channels=16)
        
        self.dtconv_s2 = nn.Conv2d(8, 16, kernel_size=(1, 62), groups=8, padding='same')
        self.bn_s2 = nn.GroupNorm(num_groups=4, num_channels=16)
        
        self.dtconv_s3 = nn.Conv2d(8, 16, kernel_size=(1, 31), groups=8, padding='same')
        self.bn_s3 = nn.GroupNorm(num_groups=4, num_channels=16)
        self.fms_relu = nn.ReLU()
        
        self.fms_ap = nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4))
        
        # ==========================================
        # F_HFL: High-level Feature Learning
        # ==========================================
        # phi_sep^(1)
        self.hfl_dtconv1 = nn.Conv2d(48, 96, kernel_size=(1, 31), groups=48, padding='same')
        self.hfl_bn1 = nn.GroupNorm(num_groups=8, num_channels=96)
        self.hfl_pconv1 = nn.Conv2d(96, 96, kernel_size=(1, 1))
        self.hfl_bn2 = nn.GroupNorm(num_groups=8, num_channels=96)
        
        # phi_sep^(2)
        self.hfl_dtconv2 = nn.Conv2d(96, 192, kernel_size=(1, 31), groups=96, padding='same')
        self.hfl_bn3 = nn.GroupNorm(num_groups=8, num_channels=192)
        self.hfl_pconv2 = nn.Conv2d(192, 48, kernel_size=(1, 1))
        self.hfl_bn4 = nn.GroupNorm(num_groups=4, num_channels=48)
        self.hfl_relu = nn.ReLU()
        
        # Shortcut Connection Pointwise Conv
        self.shortcut_pconv = nn.Conv2d(48, 48, kernel_size=(1, 1))
        
        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        
        # ==========================================
        # F_c: Classifier
        # ==========================================
        self.fc = nn.Linear(48, num_classes)

    def forward(self, x):
        # x shape: (B, 1, 32, 500)
        
        # 1. Spatial Information Integration (F_pre)
        x_r = x[:, :, 0:16, :] 
        x_l = x[:, :, 16:32, :]
        o1_r = self.sconv_r(x_r) # (B, 1, 1, 500)
        o1_l = self.sconv_l(x_l) # (B, 1, 1, 500)
        o1 = torch.cat([o1_r, o1_l], dim=2) # (B, 1, 2, 500)
        
        # 2. Spatial Analysis (F_s)
        o2 = self.fs_sconv(o1) # (B, 8, 1, 500)
        o2 = self.fs_gn(o2)
        o2 = self.fs_relu(o2)
        
        # 3. Multiscale Analysis (F_MS)
        o3_1 = self.fms_relu(self.bn_s1(self.dtconv_s1(o2))) # (B, 16, 1, 500)
        o3_2 = self.fms_relu(self.bn_s2(self.dtconv_s2(o2))) # (B, 16, 1, 500)
        o3_3 = self.fms_relu(self.bn_s3(self.dtconv_s3(o2))) # (B, 16, 1, 500)
        
        o3 = torch.cat([o3_1, o3_2, o3_3], dim=1) # (B, 48, 1, 500)
        o4 = self.fms_ap(o3) # (B, 48, 1, 125)
        
        # 4. High-Level Feature Learning (F_HFL)
        # phi_sep^(1)
        o_hfl = self.hfl_relu(self.hfl_bn1(self.hfl_dtconv1(o4)))
        o_hfl = self.hfl_relu(self.hfl_bn2(self.hfl_pconv1(o_hfl)))
        
        # phi_sep^(2)
        o_hfl = self.hfl_relu(self.hfl_bn3(self.hfl_dtconv2(o_hfl)))
        o_hfl = self.hfl_relu(self.hfl_bn4(self.hfl_pconv2(o_hfl)))
        
        # Shortcut
        shortcut = self.shortcut_pconv(o4)
        o8 = o_hfl + shortcut
        
        # GAP
        features = self.gap(o8) # (B, 48, 1, 1)
        features = features.view(features.size(0), -1) # (B, 48)
        
        # 5. Classifier
        logits = self.fc(features) # (B, 2)
        return logits
    

class EnsembleClassifier:
    def __init__(self, model, chunk_size=500):
        """
        chunk_size: number of temporal samples for a 2s window (at 250Hz = 500 samples)
        """
        self.model = model
        self.chunk_size = chunk_size
        self.model.eval()

    def predict(self, eeg_trial):
        """
        eeg_trial: tensor of shape (1, 1, 32, Total_Samples) e.g., 10 seconds = 2500 samples
        """
        total_samples = eeg_trial.size(-1)
        num_chunks = total_samples // self.chunk_size
        
        predictions = []
        with torch.no_grad():
            for i in range(num_chunks):
                start = i * self.chunk_size
                end = start + self.chunk_size
                chunk = eeg_trial[:, :, :, start:end]
                
                logits = self.model(chunk)
                prob = F.softmax(logits, dim=1)
                pred_label = torch.argmax(prob, dim=1).item()
                predictions.append(pred_label)
        
        # Majority voting fusion
        hc_votes = predictions.count(0)
        mdd_votes = predictions.count(1)
        
        final_label = 1 if mdd_votes > hc_votes else 0
        return final_label, predictions
    

def local_client_update(model, dataloader, epochs, device):
    """
    Executes training on a localized dataset. This abstraction makes it trivial 
    to drop in a differential privacy engine or utilize within an FL client node.
    """
    model.to(device)
    model.train()
    
    # Paper specifics: Cross Entropy Loss + Adam Optimizer (Kingma & Ba params)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8)
    
    # [Optional] Attach local DP mechanisms here:
    # privacy_engine = PrivacyEngine()
    # model, optimizer, dataloader = privacy_engine.make_private(...)
    
    for epoch in range(epochs):
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f} | Acc: {100.*correct/total:.2f}%")
        
    return model.state_dict()
