import path from 'path';
import prisma from '@/server/prisma';
import {
  defaultDatasetsFolder,
  defaultDataRoot,
  defaultModelsFolder,
  defaultTrainFolder,
  legacyDefaultModelsFolder,
  TOOLKIT_ROOT,
} from '@/paths';
import { getRootEnvModelsPath } from '../../cron/rootModelsPath';
import NodeCache from 'node-cache';

const myCache = new NodeCache();

export const flushCache = () => {
  myCache.flushAll();
};

export const getDatasetsRoot = async () => {
  const key = 'DATASETS_FOLDER';
  let datasetsPath = myCache.get(key) as string;
  if (datasetsPath) {
    return datasetsPath;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: 'DATASETS_FOLDER',
    },
  });
  datasetsPath = defaultDatasetsFolder;
  if (row?.value && row.value !== '') {
    datasetsPath = row.value;
  }
  // Strip trailing slashes; the routes' `root + path.sep` prefix checks 403
  // on every file if the stored path ends with a separator.
  datasetsPath = path.resolve(datasetsPath);
  myCache.set(key, datasetsPath);
  return datasetsPath as string;
};

export const getTrainingFolder = async () => {
  const key = 'TRAINING_FOLDER';
  let trainingRoot = myCache.get(key) as string;
  if (trainingRoot) {
    return trainingRoot;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  trainingRoot = defaultTrainFolder;
  if (row?.value && row.value !== '') {
    trainingRoot = row.value;
  }
  trainingRoot = path.resolve(trainingRoot);
  myCache.set(key, trainingRoot);
  return trainingRoot as string;
};

export const getHFToken = async () => {
  const key = 'HF_TOKEN';
  let token = myCache.get(key) as string;
  if (token) {
    return token;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  token = '';
  if (row?.value && row.value !== '') {
    token = row.value;
  }
  myCache.set(key, token);
  return token;
};

export const getDataRoot = async () => {
  const key = 'DATA_ROOT';
  let dataRoot = myCache.get(key) as string;
  if (dataRoot) {
    return dataRoot;
  }
  let row = await prisma.settings.findFirst({
    where: {
      key: key,
    },
  });
  dataRoot = defaultDataRoot;
  if (row?.value && row.value !== '') {
    dataRoot = row.value;
  }
  dataRoot = path.resolve(dataRoot);
  myCache.set(key, dataRoot);
  return dataRoot;
};

export const getDefaultModelsPath = async () => (await getRootEnvModelsPath(TOOLKIT_ROOT)) || defaultModelsFolder;

// Match the job launcher: process env, custom setting, root .env, then the platform default.
export const getModelsPath = async () => {
  if (process.env.MODELS_PATH && process.env.MODELS_PATH.trim() !== '') return process.env.MODELS_PATH;
  const row = await prisma.settings.findFirst({ where: { key: 'MODELS_PATH' } });
  if (row?.value && row.value !== legacyDefaultModelsFolder && row.value !== defaultModelsFolder) return row.value;
  return getDefaultModelsPath();
};
