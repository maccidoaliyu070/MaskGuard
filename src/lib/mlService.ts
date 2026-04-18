import * as tf from '@tensorflow/tfjs';
import * as mobilenet from '@tensorflow-models/mobilenet';

export interface TrainingStats {
  epoch: number;
  loss: number;
  accuracy: number;
}

export class MLService {
  private static instance: MLService;
  private mobilenetModel: mobilenet.MobileNet | null = null;
  private classifierModel: tf.LayersModel | null = null;
  private isTrained = false;

  private constructor() {}

  public static getInstance(): MLService {
    if (!MLService.instance) {
      MLService.instance = new MLService();
    }
    return MLService.instance;
  }

  async loadModels() {
    this.mobilenetModel = await mobilenet.load({
      version: 2,
      alpha: 0.75,
    });
    console.log('MobileNet Loaded');
  }

  createClassifierModel(inputShape: number[]) {
    const layers: tf.layers.Layer[] = [];

    // If input is 4D [batch, h, w, c], we see [h, w, c] in inputShape.
    // If it is already flattened [batch, features], we see [features] in inputShape.
    if (inputShape.length === 3) {
      layers.push(tf.layers.globalAveragePooling2d({ inputShape }));
    }

    layers.push(
      tf.layers.dense({
        units: 100,
        activation: 'relu',
        kernelInitializer: 'varianceScaling',
        useBias: true,
        // Only provide inputShape if it's the first layer in the sequence
        inputShape: inputShape.length === 1 ? inputShape : undefined,
      })
    );

    layers.push(
      tf.layers.dense({
        units: 2, // With Mask, Without Mask
        activation: 'softmax',
        kernelInitializer: 'varianceScaling',
        useBias: false,
      })
    );

    this.classifierModel = tf.sequential({ layers });

    this.classifierModel.compile({
      optimizer: tf.train.adam(0.0001),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
  }

  async train(
    withMaskImages: HTMLImageElement[],
    withoutMaskImages: HTMLImageElement[],
    onProgress: (stats: TrainingStats) => void
  ) {
    if (!this.mobilenetModel) throw new Error('Models not loaded');

    const xs: tf.Tensor[] = [];
    const ys: tf.Tensor[] = [];

    // Process images
    const processImageBatch = async (images: HTMLImageElement[], label: number) => {
      for (const img of images) {
        const tensor = tf.browser.fromPixels(img)
          .resizeNearestNeighbor([224, 224])
          .toFloat()
          .expandDims();
        
        // Extract features from mobilenet
        const activations = this.mobilenetModel!.infer(tensor, true) as tf.Tensor;
        xs.push(activations);
        ys.push(tf.oneHot(tf.tensor1d([label], 'int32'), 2));
        
        tensor.dispose();
      }
    };

    await processImageBatch(withMaskImages, 0);
    await processImageBatch(withoutMaskImages, 1);

    if (xs.length === 0) return;

    if (!this.classifierModel) {
      // Get the shape of activations dynamically from the first sample
      const featureShape = xs[0].shape.slice(1); // Remove batch dim
      this.createClassifierModel(featureShape);
    }

    const xTrain = tf.concat(xs);
    const yTrain = tf.concat(ys);

    await this.classifierModel!.fit(xTrain, yTrain, {
      batchSize: 4,
      epochs: 20,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          onProgress({
            epoch,
            loss: logs?.loss || 0,
            accuracy: logs?.acc || 0,
          });
        },
      },
    });

    xTrain.dispose();
    yTrain.dispose();
    xs.forEach(t => t.dispose());
    ys.forEach(t => t.dispose());
    
    this.isTrained = true;
  }

  async predict(input: HTMLImageElement | HTMLVideoElement): Promise<{ label: string; confidence: number }> {
    if (!this.classifierModel || !this.mobilenetModel) throw new Error('Not initialized');

    return tf.tidy(() => {
      const tensor = tf.browser.fromPixels(input)
        .resizeNearestNeighbor([224, 224])
        .toFloat()
        .expandDims();

      const activations = this.mobilenetModel!.infer(tensor, true) as tf.Tensor;
      const prediction = this.classifierModel!.predict(activations) as tf.Tensor;
      const probabilities = prediction.dataSync();
      
      const labelIndex = probabilities[0] > probabilities[1] ? 0 : 1;
      return {
        label: labelIndex === 0 ? 'With Mask' : 'Without Mask',
        confidence: probabilities[labelIndex],
      };
    });
  }

  async saveModel() {
    if (!this.classifierModel) return;
    await this.classifierModel.save('downloads://trained-mask-model');
  }

  reset() {
    if (this.classifierModel) {
      this.classifierModel.dispose();
      this.classifierModel = null;
    }
    this.isTrained = false;
  }
}
