#!/bin/bash
#PBS -N 
#PBS -q gpus
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1
#PBS -l walltime=12:00:00
#PBS -W group_list=x-ccast-prj-juali
#PBS -j oe
#PBS -M minakshi.arya@ndsu.edu
#PBS -m abe
#PBS -o /mmfs1/scratch/minakshi.arya/LLMResearch/logs/


