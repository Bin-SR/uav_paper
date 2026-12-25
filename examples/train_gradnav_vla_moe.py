# Copyright (c) 2022 NVIDIA CORPORATION.  All rights reserved.
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

# gradient-based policy optimization by actor critic method
import sys, os

project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_dir)

import argparse

import envs
import algorithms.gradnav_vla_moe as gradnav_vla
import os
import sys
import yaml
import torch

import numpy as np
import copy

from utils.common import *


def parse_arguments(description="Testing Args", custom_parameters=[]):
    parser = argparse.ArgumentParser()

    for argument in custom_parameters:
        if ("name" in argument) and ("type" in argument or "action" in argument):
            help_str = ""
            if "help" in argument:
                help_str = argument["help"]

            if "type" in argument:
                if "default" in argument:
                    parser.add_argument(argument["name"], type=argument["type"], default=argument["default"], help=help_str)
                else:
                    print("ERROR: default must be specified if using type")
            elif "action" in argument:
                parser.add_argument(argument["name"], action=argument["action"], help=help_str)
        else:
            print()
            print("ERROR: command line argument name, type/action must be defined, argument not added to parser")
            print("supported keys: name, type, default, action, help")
            print()
    
    args = parser.parse_args()
    
    if args.test:
        args.play = args.test
        args.train = False
    elif args.play:
        args.train = False
    else:
        args.train = True

    return args

def get_args(): # TODO: delve into the arguments
    custom_parameters = [
        {"name": "--test", "action": "store_true", "default": False,
            "help": "Run trained policy, no training"},
        {"name": "--cfg", "type": str, "default": "./cfg/shac/ant.yaml",
            "help": "Configuration file for training/playing"},
        {"name": "--play", "action": "store_true", "default": False,
            "help": "Run trained policy, the same as test"},
        {"name": "--checkpoint", "type": str, "default": "Base",
            "help": "Path to the saved weights"},
        {"name": "--logdir", "type": str, "default": "logs/tmp/shac/"},
        {"name": "--save-interval", "type": int, "default": 0},
        {"name": "--no-time-stamp", "action": "store_true", "default": False,
            "help": "whether not add time stamp at the log path"},
        {"name": "--device", "type": str, "default": "cuda:0"},
        {"name": "--seed", "type": int, "default": 0, "help": "Random seed"},
        {"name": "--render", "action": "store_true", "default": False,
            "help": "whether generate rendering file."}]
    
    custom_parameters.extend([
        {"name": "--lab-task", "type": int, "default": None, "help": "Lab evaluation: 0 left, 1 middle, 2 right"},
        {"name": "--lab-split", "type": str, "default": None, "help": "Evaluation wording: train or heldout"},
        {"name": "--lab-fixed-start", "action": "store_true", "default": False, "help": "Use nominal lab pose"},
    ])
    # parse arguments
    args = parse_arguments(
        description="GradNav",
        custom_parameters=custom_parameters)
    
    return args

if __name__ == '__main__':
    args = get_args()

    with open(args.cfg, 'r') as f:
        cfg_train = yaml.load(f, Loader=yaml.SafeLoader)

    params = cfg_train["params"]
    lab = params.get("env_hyper", {}).get("LAB_EPISODES")
    if args.lab_task is not None or args.lab_split is not None or args.lab_fixed_start:
        if lab is None or args.train:
            raise ValueError("Lab evaluation flags require drone_lab_random.yaml and --play")
        if args.lab_task is not None:
            if args.lab_task not in range(3):
                raise ValueError("Expected task 0, 1 or 2")
            params["config"]["player"]["task"] = args.lab_task
        if args.lab_split is not None:
            if args.lab_split not in ("train", "heldout"):
                raise ValueError("Expected train or heldout")
            lab["eval_split"] = args.lab_split
        if args.lab_fixed_start:
            lab["random_start"] = False
    if args.play or args.test:
        cfg_train["params"]["config"]["num_actors"] = cfg_train["params"]["config"].get("player", {}).get("num_actors", 1)

    if not args.no_time_stamp:
        map_name = cfg_train["params"]["config"].get("map_name", 'gate_mid')
        args.logdir = os.path.join(os.path.join(args.logdir, map_name), 
                                   get_time_stamp())
    
    args.device = torch.device(args.device)

    vargs = vars(args)

    cfg_train["params"]["general"] = {}
    for key in vargs.keys():
        cfg_train["params"]["general"][key] = vargs[key]

    traj_optimizer = gradnav_vla.GradNav(cfg_train)

    if args.train:
        traj_optimizer.train()
    else:
        traj_optimizer.play(cfg_train)