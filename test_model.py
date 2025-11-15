from cnn_localizer import MultiPersonLocalizer
import torch

model = MultiPersonLocalizer()
x = torch.randn(1,3,128,128)

y = model(x)
print("Output size:", y.shape)
