# Copyright (c) 2025 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import torch.utils.data as data
import json
import random
from PIL import Image
import numpy as np
import torch
import os


def prepare_training_masks(items, class_mapping, device):
	"""Use mosaic class labels directly, retaining single-defect dataset support."""
	if 'img_mask_type' in items:
		return items['img_mask_type'].to(device).long(), items['img_mask_b'].to(device)
	foreground = items['img_mask'].to(device) > 0.5
	class_ids = torch.tensor(
		[class_mapping[name] for name in items['defect_cls']], device=device
	)
	class_ids = class_ids.view((-1,) + (1,) * (foreground.ndim - 1))
	return foreground.long() * class_ids, foreground.float()


def _load_type_mask(binary_mask, defect_name, class_mapping):
	"""Assign a defect ID only to foreground pixels; background stays zero."""
	foreground = np.asarray(binary_mask) > 0
	labels = np.zeros(foreground.shape, dtype=np.uint8)
	labels[foreground] = class_mapping[defect_name]
	return Image.fromarray(labels)


def _combine_defect_images(dataset, cls_name):
	"""Paste images, binary masks and optional class masks at identical locations."""
	img_root = os.path.join(dataset.root, cls_name, 'test')
	tiles = []
	for _ in range(4):
		defect = random.choice(os.listdir(img_root))
		filename = random.choice(os.listdir(os.path.join(img_root, defect)))
		img = Image.open(os.path.join(img_root, defect, filename)).convert('RGB')
		if defect == 'good':
			mask = Image.new('L', img.size, 0)
		else:
			mask_path = os.path.join(
				dataset.root, cls_name, 'ground_truth', defect, filename[:3] + '_mask.png'
			)
			foreground = np.asarray(Image.open(mask_path).convert('L')) > 0
			mask = Image.fromarray(foreground.astype(np.uint8) * 255)
		tiles.append((img, mask, defect))

	width, height = tiles[0][0].size
	image = Image.new('RGB', (2 * width, 2 * height))
	binary_mask = Image.new('L', image.size, 0)
	type_mask = Image.new('L', image.size, 0) if dataset.class_mapping is not None else None
	for i, (tile, mask, defect) in enumerate(tiles):
		if tile.size != (width, height) or mask.size != tile.size:
			raise ValueError('Mosaic images and masks must have matching tile sizes.')
		offset = ((i % 2) * width, (i // 2) * height)
		image.paste(tile, offset)
		binary_mask.paste(mask, offset)
		if type_mask is not None:
			type_mask.paste(_load_type_mask(mask, defect, dataset.class_mapping), offset)
	return image, binary_mask, type_mask


def _get_defect_item(dataset, index):
	record = dataset.data_all[index]
	img_path, mask_path = record['img_path'], record['mask_path']
	cls_name = record['cls_name']
	# Metadata specie_name may be "object"/"texture"; the folder identifies the defect.
	defect = os.path.basename(os.path.dirname(img_path.replace('\\', '/')))
	is_mosaic = random.random() < dataset.aug_rate
	if is_mosaic:
		img, mask, type_mask = _combine_defect_images(dataset, cls_name)
	else:
		img = Image.open(os.path.join(dataset.root, img_path)).convert('RGB')
		if record['anomaly'] == 0:
			defect = 'good'
			mask = Image.new('L', img.size, 0)
		else:
			foreground = np.asarray(Image.open(os.path.join(dataset.root, mask_path)).convert('L')) > 0
			mask = Image.fromarray(foreground.astype(np.uint8) * 255)
		type_mask = (
			_load_type_mask(mask, defect, dataset.class_mapping)
			if dataset.class_mapping is not None else None
		)

	anomaly = int(np.any(np.asarray(mask) > 0)) if is_mosaic else record['anomaly']
	result = {
		'img': dataset.transform(img) if dataset.transform is not None else img,
		'img_mask': dataset.target_transform(mask) if dataset.target_transform is not None else mask,
		'cls_name': cls_name,
		'anomaly': anomaly,
		# This is the source record path, not a persisted mosaic image.
		'img_path': os.path.join(dataset.root, img_path),
	}
	if type_mask is not None:
		target = dataset.class_target_transform(type_mask)
		if not torch.is_tensor(target) or target.dtype != torch.long:
			raise TypeError('class_target_transform must return an integer torch.long label map.')
		# Both losses use the same transformed categorical boundaries.
		result['img_mask_type'] = target
		result['img_mask_b'] = (target > 0).float()
	return result

class VisaDataset(data.Dataset):
	def __init__(self, root, transform, target_transform, mode='test', k_shot=0, save_dir=None, obj_name=None):
		self.root = root
		self.transform = transform
		self.target_transform = target_transform

		self.data_all = []
		meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
		name = self.root.split('/')[-1]
		meta_info = meta_info[mode]
		if mode == 'train':
			self.cls_names = [obj_name]
			save_dir = os.path.join(save_dir, 'k_shot.txt')
		else:
			if obj_name is None:
				self.cls_names = list(meta_info.keys())
			else:
				self.cls_names = [obj_name]
		for cls_name in self.cls_names:
			if mode == 'train':
				data_tmp = meta_info[cls_name]
				indices = torch.randint(0, len(data_tmp), (k_shot,))
				for i in range(len(indices)):
					self.data_all.append(data_tmp[indices[i]])
					with open(save_dir, "a") as f:
						f.write(data_tmp[indices[i]]['img_path'] + '\n')
			else:
				self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def __getitem__(self, index):
		data = self.data_all[index]
		img_path, mask_path, cls_name, specie_name, anomaly = data['img_path'], data['mask_path'], data['cls_name'], \
															  data['specie_name'], data['anomaly']
		img = Image.open(os.path.join(self.root, img_path))
		if anomaly == 0:
			img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
		else:
			img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
			img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(
			img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		img_mask = [] if img_mask is None else img_mask

		return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
				'img_path': os.path.join(self.root, img_path)}

class VisaDatasetV2(data.Dataset):
	def __init__(self, root, transform, target_transform, k_shot=0, save_dir=None, obj_name=None):
		self.root = root
		self.transform = transform
		self.target_transform = target_transform

		self.data_all = []
		meta_info = json.load(open(f'{self.root}/meta_wo_md.json', 'r'))
		name = self.root.split('/')[-1]

		self.cls_names = list(meta_info.keys())
		for cls_name in self.cls_names:
			self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def __getitem__(self, index):
		data = self.data_all[index]
		img_path, mask_path, cls_name, anomaly, defect_cls = data['img_path'], data['mask_path'], data['cls_name'], data['anomaly'], data['defect_cls']
		img = Image.open(os.path.join(self.root, img_path))
		if anomaly == 0:
			img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
		else:
			img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
			img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(
			img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		img_mask = [] if img_mask is None else img_mask

		return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
				'img_path': os.path.join(self.root, img_path), 'defect_cls': defect_cls}
	
class MVTecDataset(data.Dataset):
	def __init__(self, root, transform, target_transform, aug_rate, mode='test', k_shot=0, save_dir=None, obj_name=None, class_mapping=None, class_target_transform=None):
		if (class_mapping is None) != (class_target_transform is None):
			raise ValueError('class_mapping and class_target_transform must be supplied together.')
		self.class_mapping = class_mapping
		self.class_target_transform = class_target_transform
		self.root = root
		self.transform = transform
		self.target_transform = target_transform
		self.aug_rate = aug_rate

		self.data_all = []
		meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
		name = self.root.split('/')[-1]
		meta_info = meta_info[mode]

		if mode == 'train':
			self.cls_names = [obj_name]
			save_dir = os.path.join(save_dir, 'k_shot.txt')
		else:
			self.cls_names = list(meta_info.keys())
		for cls_name in self.cls_names:
			if mode == 'train':
				data_tmp = meta_info[cls_name]
				indices = torch.randint(0, len(data_tmp), (k_shot,))
				for i in range(len(indices)):
					self.data_all.append(data_tmp[indices[i]])
					with open(save_dir, "a") as f:
						f.write(data_tmp[indices[i]]['img_path'] + '\n')
			else:
				self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def combine_img(self, cls_name):
		image, binary_mask, type_mask = _combine_defect_images(self, cls_name)
		if type_mask is None:
			return image, binary_mask
		return image, binary_mask, type_mask

	def __getitem__(self, index):
		return _get_defect_item(self, index)


class MPDDDataset(data.Dataset):
	def __init__(self, root, transform, target_transform, aug_rate, mode='test', k_shot=0, save_dir=None, obj_name=None, class_mapping=None, class_target_transform=None):
		if (class_mapping is None) != (class_target_transform is None):
			raise ValueError('class_mapping and class_target_transform must be supplied together.')
		self.class_mapping = class_mapping
		self.class_target_transform = class_target_transform
		self.root = root
		self.transform = transform
		self.target_transform = target_transform
		self.aug_rate = aug_rate

		self.data_all = []
		meta_info = json.load(open(f'{self.root}/meta.json', 'r'))
		name = self.root.split('/')[-1]
		meta_info = meta_info[mode]

		if mode == 'train':
			self.cls_names = [obj_name]
			save_dir = os.path.join(save_dir, 'k_shot.txt')
		else:
			if obj_name is None:
				self.cls_names = list(meta_info.keys())
			else:
				self.cls_names = [obj_name]
		for cls_name in self.cls_names:
			if mode == 'train':
				data_tmp = meta_info[cls_name]
				indices = torch.randint(0, len(data_tmp), (k_shot,))
				for i in range(len(indices)):
					self.data_all.append(data_tmp[indices[i]])
					with open(save_dir, "a") as f:
						f.write(data_tmp[indices[i]]['img_path'] + '\n')
			else:
				self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def combine_img(self, cls_name):
		image, binary_mask, type_mask = _combine_defect_images(self, cls_name)
		if type_mask is None:
			return image, binary_mask
		return image, binary_mask, type_mask

	def __getitem__(self, index):
		return _get_defect_item(self, index)


class MADDataset(data.Dataset):
	def __init__(self, root, transform, target_transform, mode='test', k_shot=0, save_dir=None, obj_name=None):
		self.root = root
		self.transform = transform
		self.target_transform = target_transform

		self.data_all = []
		meta_info = json.load(open(f'{self.root}/meta.json', 'r'))[mode]

		if mode == 'train':
			self.cls_names = [obj_name]
			save_dir = os.path.join(save_dir, 'k_shot.txt')
		else:
			self.cls_names = list(meta_info.keys())
		for cls_name in self.cls_names:
			if mode == 'train':
				data_tmp = meta_info[cls_name]
				indices = torch.randint(0, len(data_tmp), (k_shot,))
				for i in range(len(indices)):
					self.data_all.append(data_tmp[indices[i]])
					with open(save_dir, "a") as f:
						f.write(data_tmp[indices[i]]['img_path'] + '\n')
			else:
				self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def __getitem__(self, index):
		data = self.data_all[index]
		img_path, mask_path, cls_name, anomaly, defect_cls = data['img_path'], data['mask_path'], data['product_cls'], data['anomaly'], data['defect_cls']
		img = Image.open(os.path.join(self.root, img_path))
		if anomaly == 0:
			img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
		else:
			img_mask = np.array(Image.open(os.path.join(self.root, mask_path)).convert('L')) > 0
			img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(
			img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		img_mask = [] if img_mask is None else img_mask
		
		return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
				'img_path': os.path.join(self.root, img_path), 'defect_cls': defect_cls}
	


class RealIADDataset_v2(data.Dataset):
	def __init__(self, root, transform, target_transform, aug_rate, mode='test', k_shot=0, save_dir=None, obj_name=None):
		self.root = root
		self.transform = transform
		self.target_transform = target_transform
		self.aug_rate = aug_rate

		self.data_all = []
		meta_path = os.path.join(self.root, 'meta.json')
		if not os.path.exists(meta_path):
			meta_path = os.path.join(self.root, 'meta1.json')
		meta_info = json.load(open(meta_path, 'r'))
		name = self.root.split('/')[-1]
		meta_info = meta_info[mode]

		if mode == 'train':
			self.cls_names = [obj_name]
			save_dir = os.path.join(save_dir, 'k_shot.txt')
		else:
			self.cls_names = list(meta_info.keys())
		for cls_name in self.cls_names:
			if mode == 'train':
				data_tmp = meta_info[cls_name]
				indices = torch.randint(0, len(data_tmp), (k_shot,))
				for i in range(len(indices)):
					self.data_all.append(data_tmp[indices[i]])
					with open(save_dir, "a") as f:
						f.write(data_tmp[indices[i]]['img_path'] + '\n')
			else:
				self.data_all.extend(meta_info[cls_name])
		self.length = len(self.data_all)

	def __len__(self):
		return self.length

	def get_cls_names(self):
		return self.cls_names

	def combine_img(self, cls_name):
		img_paths = os.path.join(self.root, cls_name, 'test')
		img_ls = []
		mask_ls = []
		for i in range(4):
			defect = os.listdir(img_paths)
			random_defect = random.choice(defect)
			files = os.listdir(os.path.join(img_paths, random_defect))
			random_file = random.choice(files)
			img_path = os.path.join(img_paths, random_defect, random_file)
			mask_path = os.path.join(self.root, cls_name, 'ground_truth', random_defect, random_file[:3] + '_mask.png')
			img = Image.open(img_path)
			img_ls.append(img)
			if random_defect == 'good':
				img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
			else:
				img_mask = np.array(Image.open(mask_path).convert('L')) > 0
				img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
			mask_ls.append(img_mask)
		# image
		image_width, image_height = img_ls[0].size
		result_image = Image.new("RGB", (2 * image_width, 2 * image_height))
		for i, img in enumerate(img_ls):
			row = i // 2
			col = i % 2
			x = col * image_width
			y = row * image_height
			result_image.paste(img, (x, y))

		# mask
		result_mask = Image.new("L", (2 * image_width, 2 * image_height))
		for i, img in enumerate(mask_ls):
			row = i // 2
			col = i % 2
			x = col * image_width
			y = row * image_height
			result_mask.paste(img, (x, y))

		return result_image, result_mask

	def __getitem__(self, index):
		data = self.data_all[index]
		img_path, mask_path, cls_name, anomaly, defect_cls = data['img_path'], data['mask_path'], data['cls_name'], data['anomaly'], data['defect_cls']
															   
		random_number = random.random()
		if random_number < self.aug_rate:
			img, img_mask = self.combine_img(cls_name)
		else:
			img = Image.open(os.path.join(self.root, cls_name, img_path))
			if anomaly == 0:
				img_mask = Image.fromarray(np.zeros((img.size[0], img.size[1])), mode='L')
			else:
				img_mask = np.array(Image.open(os.path.join(self.root, cls_name, mask_path)).convert('L')) > 0
				img_mask = Image.fromarray(img_mask.astype(np.uint8) * 255, mode='L')
		# transforms
		img = self.transform(img) if self.transform is not None else img
		img_mask = self.target_transform(
			img_mask) if self.target_transform is not None and img_mask is not None else img_mask
		img_mask = [] if img_mask is None else img_mask
		return {'img': img, 'img_mask': img_mask, 'cls_name': cls_name, 'anomaly': anomaly,
				'img_path': os.path.join(self.root, cls_name, img_path), 'defect_cls':defect_cls}
	