"""Batched image-only whole-card geometry and direction correction for both modalities."""
from concurrent.futures import ThreadPoolExecutor
import time
import cv2
from whole_card import process_card

class WholeCardProcessor:
    def __init__(self,orientation_model,device='gpu:0',workers=8,max_pixels=262144,margin=.025):
        from paddlex import create_model
        cv2.setNumThreads(1)
        self.max_pixels=max_pixels
        self.margin=margin
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.orientation=create_model(model_name='PP-LCNet_x1_0_doc_ori',model_dir=str(orientation_model),device=device)

    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)

    def geometry(self,path):
        started=time.perf_counter();image=cv2.imread(str(path));decode=time.perf_counter()-started
        if image is None:raise ValueError('Unreadable scan: '+str(path))
        corrected,info=process_card(image,max_pixels=self.max_pixels,margin=self.margin)
        return corrected,dict(decode_seconds=decode,**info)

    def submit_geometry(self,paths):
        """Start a batch's geometry in the worker pool; pass the futures to orient_batch later."""
        return [self.pool.submit(self.geometry,path) for path in paths]

    def orient_batch(self,futures):
        """Wait for a submitted batch's geometry, then run the batched orientation model on it."""
        if not futures:return [],dict(samples=0)
        started=time.perf_counter()
        geometries=[future.result() for future in futures];geometry=time.perf_counter()-started
        tick=time.perf_counter()
        predictions=list(self.orientation.predict([image for image,_ in geometries],batch_size=len(futures)))
        orientation=time.perf_counter()-tick
        result=[]
        for (image,info),prediction in zip(geometries,predictions,strict=True):
            degrees=int(prediction['label_names'][0]);confidence=float(prediction['scores'][0])
            if degrees not in (0,180):raise ValueError(f'Unexpected landscape-card orientation: {degrees}')
            if degrees==180:image=cv2.rotate(image,cv2.ROTATE_180)
            result.append((image,dict(**info,orientation_degrees=degrees,orientation_confidence=confidence)))
        return result,dict(samples=len(futures),geometry_decode_wall_seconds=geometry,
            orientation_wall_seconds=orientation,wall_seconds=time.perf_counter()-started)

    def process_batch(self,paths):
        if not paths:return [],dict(samples=0)
        return self.orient_batch(self.submit_geometry(paths))
