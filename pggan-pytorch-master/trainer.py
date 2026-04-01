import dataloader as DL
from config import config
import network as net
from math import floor, ceil
import os, sys
import torch
import torchvision.transforms as transforms
from torch.optim import Adam
from tqdm import tqdm
import tf_recorder as tensorboard
import utils as utils
import numpy as np

# --- Modern, Cross-Platform Device Setup ---
# This block will automatically use your Mac's GPU (MPS), an NVIDIA GPU (CUDA), or the CPU.
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: Apple MPS (GPU)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using device: NVIDIA CUDA (GPU)")
else:
    device = torch.device("cpu")
    print("Using device: CPU")


class trainer:
    def __init__(self, config):
        self.config = config

        # Set random seed for reproducibility
        torch.manual_seed(config.random_seed)

        self.nz = config.nz
        self.optimizer = config.optimizer

        self.resl = 2  # we start from 2^2 = 4
        self.lr = config.lr
        self.eps_drift = config.eps_drift
        self.smoothing = config.smoothing
        self.max_resl = config.max_resl
        self.trns_tick = config.trns_tick
        self.stab_tick = config.stab_tick
        self.TICK = config.TICK
        self.globalIter = 0
        self.globalTick = 0
        self.kimgs = 0
        self.stack = 0
        self.epoch = 0
        self.fadein = {'gen': None, 'dis': None}
        self.complete = {'gen': 0, 'dis': 0}
        self.phase = 'init'
        self.flag_flush_gen = False
        self.flag_flush_dis = False
        self.flag_add_noise = self.config.flag_add_noise
        self.flag_add_drift = self.config.flag_add_drift

        # --- Network and Criterion ---
        # Models are initialized and then moved to the selected device.
        self.G = net.Generator(config).to(device)
        self.D = net.Discriminator(config).to(device)

        print('Generator structure: ')
        print(self.G.model)
        print('Discriminator structure: ')
        print(self.D.model)

        self.mse = torch.nn.MSELoss().to(device)

        # Handle multi-GPU if specified
        if device.type == 'cuda' and config.n_gpu > 1:
            gpus = list(range(config.n_gpu))
            self.G = torch.nn.DataParallel(self.G, device_ids=gpus)
            self.D = torch.nn.DataParallel(self.D, device_ids=gpus)

        # Define tensors, and get dataloader.
        self.renew_everything()

        # --- Tensorboard ---
        self.use_tb = config.use_tb
        if self.use_tb:
            self.tb = tensorboard.tf_recorder()

    def resl_scheduler(self):
        '''
        this function will schedule image resolution(self.resl) progressively.
        it should be called every iteration to ensure resl value is updated properly.
        step 1. (trns_tick) --> transition in generator.
        step 2. (stab_tick) --> stabilize.
        step 3. (trns_tick) --> transition in discriminator.
        step 4. (stab_tick) --> stabilize.
        '''
        if floor(self.resl) != 2:
            self.trns_tick = self.config.trns_tick
            self.stab_tick = self.config.stab_tick

        self.batchsize = self.loader.batchsize
        delta = 1.0 / (2 * self.trns_tick + 2 * self.stab_tick)
        d_alpha = 1.0 * self.batchsize / self.trns_tick / self.TICK

        # update alpha if fade-in layer exist.
        if self.fadein['gen'] is not None:
            if self.resl % 1.0 < (self.trns_tick) * delta:
                self.fadein['gen'].update_alpha(d_alpha)
                self.complete['gen'] = self.fadein['gen'].alpha * 100
                self.phase = 'gtrns'
            elif self.resl % 1.0 >= (self.trns_tick) * delta and self.resl % 1.0 < (
                    self.trns_tick + self.stab_tick) * delta:
                self.phase = 'gstab'
        if self.fadein['dis'] is not None:
            if self.resl % 1.0 >= (self.trns_tick + self.stab_tick) * delta and self.resl % 1.0 < (
                    self.stab_tick + self.trns_tick * 2) * delta:
                self.fadein['dis'].update_alpha(d_alpha)
                self.complete['dis'] = self.fadein['dis'].alpha * 100
                self.phase = 'dtrns'
            elif self.resl % 1.0 >= (self.stab_tick + self.trns_tick * 2) * delta and self.phase != 'final':
                self.phase = 'dstab'

        prev_kimgs = self.kimgs
        self.kimgs = self.kimgs + self.batchsize
        if (self.kimgs % self.TICK) < (prev_kimgs % self.TICK):
            self.globalTick = self.globalTick + 1
            # increase linearly every tick, and grow network structure.
            prev_resl = floor(self.resl)
            self.resl = self.resl + delta
            self.resl = max(2, min(10.5, self.resl))  # clamping, range: 4 ~ 1024

            # flush network.
            if self.flag_flush_gen and self.resl % 1.0 >= (self.trns_tick + self.stab_tick) * delta and prev_resl != 2:
                if self.fadein['gen'] is not None:
                    self.fadein['gen'].update_alpha(d_alpha)
                    self.complete['gen'] = self.fadein['gen'].alpha * 100
                self.flag_flush_gen = False

                # Safely access module if using DataParallel
                G_model = self.G.module if hasattr(self.G, "module") else self.G
                G_model.flush_network()
                print(G_model.model)

                self.fadein['gen'] = None
                self.complete['gen'] = 0.0
                self.phase = 'dtrns'

            elif self.flag_flush_dis and floor(self.resl) != prev_resl and prev_resl != 2:
                if self.fadein['dis'] is not None:
                    self.fadein['dis'].update_alpha(d_alpha)
                    self.complete['dis'] = self.fadein['dis'].alpha * 100
                self.flag_flush_dis = False

                # Safely access module if using DataParallel
                D_model = self.D.module if hasattr(self.D, "module") else self.D
                D_model.flush_network()
                print(D_model.model)

                self.fadein['dis'] = None
                self.complete['dis'] = 0.0
                if floor(self.resl) < self.max_resl and self.phase != 'final':
                    self.phase = 'gtrns'

            # grow network.
            if floor(self.resl) != prev_resl and floor(self.resl) < self.max_resl + 1:
                self.lr = self.lr * float(self.config.lr_decay)
                self.G.grow_network(floor(self.resl))
                self.D.grow_network(floor(self.resl))
                self.renew_everything()
                self.fadein['gen'] = dict(self.G.model.named_children())['fadein_block']
                self.fadein['dis'] = dict(self.D.model.named_children())['fadein_block']
                self.flag_flush_gen = True
                self.flag_flush_dis = True

            if floor(self.resl) >= self.max_resl and self.resl % 1.0 >= (self.stab_tick + self.trns_tick * 2) * delta:
                self.phase = 'final'
                self.resl = self.max_resl + (self.stab_tick + self.trns_tick * 2) * delta

    def renew_everything(self):
        # renew dataloader.
        self.loader = DL.dataloader(config)
        self.loader.renew(min(floor(self.resl), self.max_resl))

        # --- Define tensors and move to device ---
        # The .to(device) call sends the tensor to the active GPU or CPU.
        self.z = torch.FloatTensor(self.loader.batchsize, self.nz).to(device)
        self.x = torch.FloatTensor(self.loader.batchsize, 3, self.loader.imsize, self.loader.imsize).to(device)
        self.real_label = torch.FloatTensor(self.loader.batchsize).fill_(1).to(device)
        self.fake_label = torch.FloatTensor(self.loader.batchsize).fill_(0).to(device)

        # ship new model to device.
        self.G.to(device)
        self.D.to(device)

        # optimizer
        betas = (self.config.beta1, self.config.beta2)
        if self.optimizer == 'adam':
            self.opt_g = Adam(filter(lambda p: p.requires_grad, self.G.parameters()), lr=self.lr, betas=betas,
                              weight_decay=0.0)
            self.opt_d = Adam(filter(lambda p: p.requires_grad, self.D.parameters()), lr=self.lr, betas=betas,
                              weight_decay=0.0)

    def feed_interpolated_input(self, x):
        if self.phase == 'gtrns' and floor(self.resl) > 2 and floor(self.resl) <= self.max_resl:
            alpha = self.complete['gen'] / 100.0
            # `transforms.Scale` is deprecated, using `transforms.Resize` instead.
            # Interpolation mode 0 is NEAREST.
            transform = transforms.Compose([transforms.ToPILImage(),
                                            transforms.Resize(size=int(pow(2, floor(self.resl) - 1)),
                                                              interpolation=transforms.InterpolationMode.NEAREST),
                                            transforms.Resize(size=int(pow(2, floor(self.resl))),
                                                              interpolation=transforms.InterpolationMode.NEAREST),
                                            transforms.ToTensor(),
                                            ])
            x_low = x.clone().add(1).mul(0.5)
            for i in range(x_low.size(0)):
                x_low[i] = transform(x_low[i]).mul(2).add(-1)
            x = torch.add(x.mul(alpha), x_low.mul(1 - alpha))

        return x.to(device)

    def add_noise(self, x):
        if not self.flag_add_noise:
            return x

        if hasattr(self, '_d_'):
            self._d_ = self._d_ * 0.9 + torch.mean(self.fx_tilde).item() * 0.1
        else:
            self._d_ = 0.0
        strength = 0.2 * max(0, self._d_ - 0.5) ** 2
        z = torch.randn(*x.size(), device=device) * strength
        return x + z

    def train(self):
        # noise for test.
        self.z_test = torch.randn(self.loader.batchsize, self.nz, device=device)

        for step in range(2, self.max_resl + 1 + 5):
            for i in tqdm(range(0, (self.trns_tick * 2 + self.stab_tick * 2) * self.TICK, self.loader.batchsize)):
                self.globalIter += 1
                self.stack += self.loader.batchsize
                if self.stack > ceil(len(self.loader.dataset)):
                    self.epoch += 1
                    self.stack = int(self.stack % (ceil(len(self.loader.dataset))))

                self.resl_scheduler()

                self.G.zero_grad()
                self.D.zero_grad()

                # --- Update Discriminator ---
                real_images = self.loader.get_batch().to(device)
                self.x = self.feed_interpolated_input(real_images)
                if self.flag_add_noise:
                    self.x = self.add_noise(self.x)

                self.z.resize_(self.loader.batchsize, self.nz).normal_(0.0, 1.0)
                with torch.no_grad():
                    self.x_tilde = self.G(self.z)

                self.fx = self.D(self.x)
                self.fx_tilde = self.D(self.x_tilde)

                # --- FIXED: Added .squeeze() to match label shapes ---
                loss_d = self.mse(self.fx.squeeze(), self.real_label) + \
                         self.mse(self.fx_tilde.squeeze(), self.fake_label)
                loss_d.backward()
                self.opt_d.step()

                # --- Update Generator ---
                self.x_tilde = self.G(self.z)  # Re-generate for gradient calculation
                fx_tilde = self.D(self.x_tilde)
                # --- FIXED: Added .squeeze() to match label shapes ---
                loss_g = self.mse(fx_tilde.squeeze(), self.real_label)
                loss_g.backward()
                self.opt_g.step()

                # --- Logging ---
                log_msg = ' [E:{0}][T:{1}][{2:6}/{3:6}]  errD: {4:.4f} | errG: {5:.4f} | [lr:{11:.5f}][cur:{6:.3f}][resl:{7:4}][{8}][{9:.1f}%][{10:.1f}%]'.format(
                    self.epoch, self.globalTick, self.stack, len(self.loader.dataset), loss_d.item(), loss_g.item(),
                    self.resl, int(pow(2, floor(self.resl))), self.phase, self.complete['gen'], self.complete['dis'],
                    self.lr)
                tqdm.write(log_msg)

                # --- Save image grid ---
                if self.globalIter % self.config.save_img_every == 0:
                    # `volatile` is deprecated. Use `torch.no_grad()` context manager.
                    with torch.no_grad():
                        x_test = self.G(self.z_test)

                    # --- FIXED: Using utils.prepare_dir to create directories ---
                    utils.prepare_dir('repo/save/grid')
                    utils.save_image_grid(x_test.data, 'repo/save/grid/{}_{}_G{}_D{}.jpg'.format(
                        int(self.globalIter / self.config.save_img_every), self.phase, self.complete['gen'],
                        self.complete['dis']))

                    utils.prepare_dir('repo/save/resl_{}'.format(int(floor(self.resl))))
                    utils.save_image_single(x_test.data,
                                            'repo/save/resl_{}/{}_{}_G{}_D{}.jpg'.format(int(floor(self.resl)),
                                                                                         int(self.globalIter / self.config.save_img_every),
                                                                                         self.phase,
                                                                                         self.complete['gen'],
                                                                                         self.complete['dis']))

                # --- Tensorboard visualization ---
                if self.use_tb:
                    # `loss_g[0].item()` is old syntax. Modern PyTorch uses `loss_g.item()`
                    self.tb.add_scalar('data/loss_g', loss_g.item(), self.globalIter)
                    self.tb.add_scalar('data/loss_d', loss_d.item(), self.globalIter)
                    self.tb.add_scalar('tick/lr', self.lr, self.globalIter)
                    self.tb.add_scalar('tick/cur_resl', int(pow(2, floor(self.resl))), self.globalIter)

    def get_state(self, target):
        model = self.G if target == 'gen' else self.D
        optimizer = self.opt_g if target == 'gen' else self.opt_d

        # Access the underlying model if it's wrapped in DataParallel
        state_dict = model.module.state_dict() if isinstance(model, torch.nn.DataParallel) else model.state_dict()

        state = {
            'resl': self.resl,
            'state_dict': state_dict,
            'optimizer': optimizer.state_dict(),
        }
        return state

    def snapshot(self, path):
        # --- FIXED: Using utils.prepare_dir to create directory ---
        utils.prepare_dir(path)

        # save every 50 ticks if the network is in a stable phase.
        ndis = 'dis_R{}_T{}.pth.tar'.format(int(floor(self.resl)), self.globalTick)
        ngen = 'gen_R{}_T{}.pth.tar'.format(int(floor(self.resl)), self.globalTick)
        if self.globalTick % 50 == 0:
            if self.phase in ['gstab', 'dstab', 'final']:
                save_path_dis = os.path.join(path, ndis)
                if not os.path.exists(save_path_dis):
                    torch.save(self.get_state('dis'), save_path_dis)
                    save_path_gen = os.path.join(path, ngen)
                    torch.save(self.get_state('gen'), save_path_gen)
                    print('[snapshot] model saved @ {}'.format(path))


if __name__ == '__main__':
    ## perform training.
    print('----------------- configuration -----------------')
    for k, v in vars(config).items():
        print('  {}: {}'.format(k, v))
    print('-------------------------------------------------')
    torch.backends.cudnn.benchmark = True  # boost speed.
    trainer = trainer(config)
    trainer.train()
