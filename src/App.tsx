/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect } from 'react';
import { 
  Camera, 
  Upload, 
  Play, 
  RotateCcw, 
  ShieldCheck, 
  ShieldAlert, 
  Activity, 
  Download,
  CheckCircle2,
  Loader2,
  Plus
} from 'lucide-react';
import { motion } from 'motion/react';
import { cn } from './lib/utils';
import { MLService, TrainingStats } from './lib/mlService';

export default function App() {
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [isTrained, setIsTrained] = useState(false);
  const [stats, setStats] = useState<TrainingStats | null>(null);
  const [prediction, setPrediction] = useState<{ label: string; confidence: number } | null>(null);
  const [useWebcam, setUseWebcam] = useState(false);
  const [testImage, setTestImage] = useState<string | null>(null);
  const [isAnalysing, setIsAnalysing] = useState(false);

  // Data
  const [withMaskImages, setWithMaskImages] = useState<string[]>([]);
  const [withoutMaskImages, setWithoutMaskImages] = useState<string[]>([]);

  const videoRef = useRef<HTMLVideoElement>(null);
  const mlService = MLService.getInstance();

  useEffect(() => {
    init();
  }, []);

  async function init() {
    setIsModelLoading(true);
    setLoadError(null);
    try {
      await mlService.loadModels();
      setIsModelLoading(false);
    } catch (error) {
      console.error('Failed to load models:', error);
      setLoadError(error instanceof Error ? error.message : 'Network error or CDN congestion');
      setIsModelLoading(false);
    }
  }

  useEffect(() => {
    // Continuous detection removed in favor of manual "Analyse" button
  }, [useWebcam, isTrained]);

  useEffect(() => {
    if (useWebcam) {
      startWebcam();
    } else {
      stopWebcam();
    }
  }, [useWebcam]);

  const startWebcam = async () => {
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      } catch (err) {
        console.error('Webcam failed:', err);
        setUseWebcam(false);
      }
    }
  };

  const stopWebcam = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
      videoRef.current.srcObject = null;
    }
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>, type: 'with' | 'without') => {
    const files = e.target.files;
    if (!files) return;

    Array.from(files).forEach((file: File) => {
      const reader = new FileReader();
      reader.onload = (ev) => {
        const result = ev.target?.result;
        if (typeof result === 'string') {
          if (type === 'with') {
            setWithMaskImages(prev => [...prev, result]);
          } else {
            setWithoutMaskImages(prev => [...prev, result]);
          }
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const startTraining = async () => {
    if (withMaskImages.length === 0 || withoutMaskImages.length === 0) {
      alert('Please upload images for both categories first.');
      return;
    }

    setIsTraining(true);
    setStats(null);

    const loadImages = async (urls: string[]) => {
      return Promise.all(urls.map(url => {
        return new Promise<HTMLImageElement>((resolve) => {
          const img = new Image();
          img.src = url;
          img.onload = () => resolve(img);
        });
      }));
    };

    try {
      const withImgs = await loadImages(withMaskImages);
      const withoutImgs = await loadImages(withoutMaskImages);

      await mlService.train(withImgs, withoutImgs, (s) => setStats(s));
      setIsTrained(true);
    } catch (e) {
      console.error(e);
    } finally {
      setIsTraining(false);
    }
  };

  const handleTestImageUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async (ev) => {
      const result = ev.target?.result;
      if (typeof result === 'string') {
        setTestImage(result);
        setPrediction(null);
        setUseWebcam(false);
      }
    };
    reader.readAsDataURL(file);
  };

  const captureWebcam = () => {
    if (videoRef.current) {
      const canvas = document.createElement('canvas');
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(videoRef.current, 0, 0);
        setTestImage(canvas.toDataURL('image/jpeg'));
        setUseWebcam(false);
        setPrediction(null);
      }
    }
  };

  const runManualAnalysis = async () => {
    if (!isTrained) {
      alert('Please train the model first.');
      return;
    }
    
    let elementToAnalyze: HTMLImageElement | HTMLVideoElement | null = null;
    
    if (testImage) {
      const img = new Image();
      img.src = testImage;
      await new Promise(resolve => img.onload = resolve);
      elementToAnalyze = img;
    } else if (useWebcam && videoRef.current) {
      elementToAnalyze = videoRef.current;
    }

    if (!elementToAnalyze) {
      alert('Please provide an image or enable camera feed.');
      return;
    }

    setIsAnalysing(true);
    try {
      const res = await mlService.predict(elementToAnalyze);
      setPrediction(res);
    } catch (e) {
      console.error(e);
    } finally {
      setIsAnalysing(false);
    }
  };

  const resetAll = () => {
    setWithMaskImages([]);
    setWithoutMaskImages([]);
    setStats(null);
    setIsTrained(false);
    setPrediction(null);
    setTestImage(null);
    mlService.reset();
  };

  if (isModelLoading || loadError) {
    return (
      <div className="flex flex-col items-center justify-center min-h-screen bg-slate-50 text-slate-900 px-6 py-12 text-center">
        {loadError ? (
          <div className="max-w-sm">
            <ShieldAlert className="w-12 h-12 mb-4 mx-auto text-red-500" />
            <h1 className="text-xl font-bold mb-2">Initialization Failed</h1>
            <p className="text-sm text-slate-500 mb-6 font-medium">
              We couldn't fetch the AI models. This may be due to a slow connection or network restrictions.
            </p>
            <div className="bg-red-50 text-red-700 text-[10px] font-mono p-3 rounded border border-red-100 mb-6 text-left overflow-x-auto">
              Error Profile: {loadError}
            </div>
            <button 
              onClick={init}
              className="btn-geometric-primary w-full h-12 text-sm font-bold flex items-center justify-center gap-2"
            >
              <RotateCcw className="w-4 h-4" />
              Retry Connection
            </button>
          </div>
        ) : (
          <>
            <Loader2 className="w-10 h-10 mb-4 animate-spin text-blue-600" />
            <p className="text-[10px] uppercase tracking-[0.2em] font-bold text-slate-400">VisionGuard | Initializing Models</p>
            <p className="text-[9px] text-slate-300 mt-2">Loading neural weights from TensorFlow Hub...</p>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col min-h-screen bg-slate-50 text-slate-900 overflow-x-hidden md:h-screen md:overflow-hidden">
      {/* Header */}
      <header className="h-20 md:h-16 bg-white border-b border-slate-200 flex flex-col md:flex-row items-center justify-between px-8 py-4 md:py-0 shrink-0 gap-4 md:gap-0">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded bg-blue-600 flex items-center justify-center text-white shrink-0">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <span className="font-bold text-lg tracking-tight">Vision<span className="text-blue-600">Guard</span></span>
        </div>
        
        <div className="flex items-center gap-4 md:gap-6">
          <span className="hidden sm:inline text-xs font-mono text-slate-400">TF.js v4.12.0</span>
          <div className={cn(
            "text-[10px] uppercase font-bold px-3 py-1 rounded-full border tracking-wider",
            isTrained 
              ? "bg-emerald-50 text-emerald-600 border-emerald-100" 
              : "bg-amber-50 text-amber-600 border-amber-100"
          )}>
            {isTrained ? 'Model Trained' : 'Training Required'}
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 flex flex-col md:grid md:grid-cols-[320px_1fr_360px] bg-slate-200 gap-[1px] md:overflow-hidden">
        {/* Data Column */}
        <section className="bg-white p-6 flex flex-col shrink-0 md:overflow-hidden">
          <h2 className="section-title text-[var(--text-muted)]">01 Data Collection</h2>
          
          <div className="flex-1 md:overflow-y-auto space-y-8 pr-2 pb-6">
            <ClassControl 
              label="With Mask"
              count={withMaskImages.length}
              images={withMaskImages}
              onUpload={(e) => handleImageUpload(e, 'with')}
            />
            
            <ClassControl 
              label="Without Mask"
              count={withoutMaskImages.length}
              images={withoutMaskImages}
              onUpload={(e) => handleImageUpload(e, 'without')}
            />
          </div>

          <div className="mt-6 pt-6 border-t border-slate-100">
            <button 
              onClick={resetAll}
              className="text-[10px] uppercase font-bold tracking-widest text-red-500 hover:text-red-700 transition-colors flex items-center gap-2"
            >
              <RotateCcw className="w-3 h-3" />
              Reset Dataset
            </button>
          </div>
        </section>

        {/* Training Column */}
        <section className="bg-slate-50 p-6 md:p-8 flex flex-col items-center md:overflow-hidden order-last md:order-none">
          <div className="w-full max-w-xl flex flex-col h-full">
            <h2 className="section-title text-[var(--text-muted)]">02 Model Training</h2>
            
            <div className="flex-1 bg-white border border-slate-200 rounded-lg p-8 md:p-12 flex flex-col items-center justify-center text-center relative mb-8 min-h-[250px] shadow-sm">
               <div className="absolute top-4 right-4 text-[10px] font-mono text-slate-300 uppercase tracking-widest">
                 Arch: MobileNetV2
               </div>

               {isTraining ? (
                 <div className="w-full">
                   <span className="text-xs uppercase font-bold text-slate-400 tracking-wider">Training Phase</span>
                   <div className="text-4xl font-extrabold text-slate-900 mt-2 mb-6">
                      Epoch {stats ? stats.epoch + 1 : 1}/20
                   </div>
                   <div className="w-full h-1 bg-slate-100 rounded-full overflow-hidden">
                     <motion.div 
                        className="h-full bg-blue-600"
                        initial={{ width: 0 }}
                        animate={{ width: `${((stats?.epoch || 0) + 1) / 20 * 100}%` }}
                     />
                   </div>
                 </div>
               ) : isTrained ? (
                 <div>
                   <CheckCircle2 className="w-12 h-12 text-emerald-500 mx-auto mb-4" />
                   <h3 className="text-xl font-bold text-slate-900 mb-2">Model Trained</h3>
                   <p className="text-sm text-slate-500 max-w-xs mx-auto">The neural network is now calibrated and ready for inference.</p>
                 </div>
               ) : (
                 <div>
                   <Activity className="w-12 h-12 text-slate-200 mx-auto mb-4" />
                   <h3 className="text-lg font-bold text-slate-400">Ready to Calibrate</h3>
                 </div>
               )}
            </div>

            <div className="grid grid-cols-2 gap-4 mb-8">
              <MetricCard label="Loss" value={stats?.loss.toFixed(4) || "0.0000"} />
              <MetricCard label="Accuracy" value={((stats?.accuracy || 0) * 100).toFixed(1) + "%"} />
            </div>

            <button 
              disabled={isTraining}
              onClick={startTraining}
              className="btn-geometric-primary w-full h-14 text-base font-bold flex items-center justify-center gap-3 shadow-lg shadow-blue-500/10"
            >
              {isTraining ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Calibrating...
                </>
              ) : isTrained ? (
                <>
                  <RotateCcw className="w-5 h-5" />
                  Retrain Model
                </>
              ) : (
                <>
                  <Play className="w-5 h-5 fill-current" />
                  Train Neural Classifier
                </>
              )}
            </button>
            <div className="text-[10px] text-center mt-4 text-slate-400 uppercase tracking-widest">
               Local inference via TensorFlow.js
            </div>
          </div>
        </section>

        {/* Inference Column */}
        <section className="bg-white p-6 md:p-8 flex flex-col md:overflow-hidden">
          <h2 className="section-title text-[var(--text-muted)]">03 Results Analysis</h2>
          
          <div className="flex-1 space-y-6 md:overflow-y-auto pr-2 pb-6">
            <div className="aspect-[4/3] bg-slate-900 rounded-lg overflow-hidden relative border border-slate-200 shadow-inner group">
              {!useWebcam && !testImage ? (
                <div className="w-full h-full flex flex-col items-center justify-center text-slate-600 gap-4">
                  <Camera className="w-10 h-10 opacity-20" />
                  <p className="text-xs uppercase font-bold tracking-widest opacity-40 text-center px-4">Ready for input (Camera or Upload)</p>
                  <button 
                    onClick={() => setUseWebcam(true)}
                    className="btn-geometric"
                  >
                    Use Live Camera
                  </button>
                </div>
              ) : (
                <>
                  {useWebcam && (
                    <div className="relative w-full h-full">
                      <video 
                        ref={videoRef}
                        autoPlay
                        muted
                        playsInline
                        className="w-full h-full object-cover scale-x-[-1]"
                      />
                      <button 
                        onClick={captureWebcam}
                        className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-blue-600 text-white text-[10px] font-bold uppercase tracking-widest px-6 py-2 rounded-full hover:bg-blue-700 transition-all shadow-lg"
                      >
                        Capture Snapshot
                      </button>
                    </div>
                  )}
                  {testImage && !useWebcam && (
                    <div className="relative w-full h-full">
                      <img src={testImage} className="w-full h-full object-contain bg-black" />
                      <button 
                        onClick={() => { setTestImage(null); setPrediction(null); }}
                        className="absolute top-4 right-4 bg-black/60 text-white p-1 rounded hover:bg-black/80 transition-all"
                      >
                         <RotateCcw className="w-4 h-4" />
                      </button>
                    </div>
                  )}
                </>
              )}
            </div>

            <button 
              disabled={!isTrained || isAnalysing || (!useWebcam && !testImage)}
              onClick={runManualAnalysis}
              className="btn-geometric-primary w-full h-12 text-sm font-bold flex items-center justify-center gap-2"
            >
              {isAnalysing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Analysing...
                </>
              ) : (
                <>
                  <ShieldCheck className="w-4 h-4" />
                  Analyse
                </>
              )}
            </button>

            <div className={cn(
              "p-6 rounded-xl border transition-all h-36 flex flex-col justify-center",
              prediction 
                ? (prediction.label === 'With Mask' ? "bg-emerald-50 border-emerald-100 text-emerald-900" : "bg-red-50 border-red-100 text-red-900")
                : "bg-slate-50 border-slate-100"
            )}>
              {prediction ? (
                <>
                  <div className={cn(
                    "text-xl font-black uppercase tracking-tight mb-3 text-center",
                    prediction.label === 'With Mask' ? "text-emerald-700" : "text-red-700"
                  )}>
                    {prediction.label === 'With Mask' ? 'Mask Detected' : 'No Mask Detected'}
                  </div>
                  <div className="w-full h-2 bg-slate-200/50 rounded-full overflow-hidden mb-2">
                    <motion.div 
                      className={cn("h-full", prediction.label === 'With Mask' ? "bg-emerald-500" : "bg-red-500")}
                      initial={{ width: 0 }}
                      animate={{ width: `${prediction.confidence * 100}%` }}
                    />
                  </div>
                  <div className="flex justify-between items-center">
                    <span className={cn(
                      "text-[10px] font-bold uppercase tracking-wider",
                      prediction.label === 'With Mask' ? "text-emerald-600/60" : "text-red-600/60"
                    )}>
                      System Confidence
                    </span>
                    <span className={cn(
                      "text-xs font-bold",
                      prediction.label === 'With Mask' ? "text-emerald-700" : "text-red-700"
                    )}>
                      {(prediction.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                </>
              ) : (
                <div className="text-center">
                  <span className="text-xs uppercase font-bold text-slate-400 tracking-widest">Awaiting Analysis...</span>
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
               <button 
                  onClick={() => mlService.saveModel()}
                  disabled={!isTrained}
                  className="btn-geometric flex items-center justify-center gap-2"
               >
                 <Download className="w-4 h-4" />
                 Download
               </button>
               <label className="btn-geometric flex items-center justify-center gap-2 cursor-pointer">
                  <input type="file" className="hidden" accept="image/*" onChange={handleTestImageUpload} />
                  <Upload className="w-4 h-4" />
                  Test Image
               </label>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

// Sub-components

function ClassControl({ label, count, images, onUpload }: { 
  label: string; 
  count: number; 
  images: string[];
  onUpload: (e: React.ChangeEvent<HTMLInputElement>) => void;
}) {
  return (
    <div className="space-y-4">
      <div className="flex justify-between items-end">
        <span className="text-sm font-semibold">{label}</span>
        <span className="text-[10px] font-bold text-blue-600 px-2 py-0.5 bg-blue-50 rounded uppercase">{count} units</span>
      </div>
      
      <div className="grid grid-cols-4 gap-2">
        {images.slice(0, 4).map((img, i) => (
          <div key={i} className="aspect-square rounded border border-slate-100 overflow-hidden bg-slate-50">
            <img src={img} className="w-full h-full object-cover" />
          </div>
        ))}
        {count > 4 && (
          <div className="aspect-square rounded border border-dashed border-slate-200 flex items-center justify-center text-[10px] font-bold text-slate-400">
            +{count - 4}
          </div>
        )}
        {count === 0 && (
          <div className="col-span-4 h-16 border border-dashed border-slate-200 rounded flex items-center justify-center text-[10px] font-bold text-slate-300 uppercase italic">
            No samples
          </div>
        )}
      </div>

      <div className="space-y-2">
        <label className="btn-geometric w-full flex items-center justify-center gap-2 cursor-pointer">
          <input type="file" multiple accept="image/*" onChange={onUpload} className="hidden" />
          <Plus className="w-4 h-4" />
          Add samples
        </label>
      </div>
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-white border border-slate-200 p-4 rounded-lg text-center">
      <span className="block text-[10px] uppercase font-bold text-slate-400 tracking-wider mb-1">{label}</span>
      <span className="text-xl font-bold text-slate-800">{value}</span>
    </div>
  );
}
