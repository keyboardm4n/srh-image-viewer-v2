from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QPushButton, QComboBox, QDoubleSpinBox
from PySide6.QtCore import Signal
import numpy as np
import imageio.v2 as imageio
from modules.i_image_module import IImageModule

OPERATIONS = ['A - Copy-Move Forgery Detection', 'B - Secret Message Extraction', 'C - Dark Evidence Recovery']


def copy_move(image):
    # Exact, textured 8x8 RGB patches. Scan every possible patch position.
    out = image.copy()
    h, w = image.shape[:2]
    if min(h, w) < 16:
        return out
    # Fingerprint four corners and center; verify full patch before marking.
    b = 8
    rgb = image[:, :, :3].astype(np.uint64)
    p = rgb[:,:,0] | (rgb[:,:,1] << 8) | (rgb[:,:,2] << 16)
    hh, ww = h-b+1, w-b+1
    keys = np.zeros((hh, ww), dtype=np.uint64)
    for dy, dx in [(0,0),(0,7),(7,0),(7,7),(3,3)]:
        keys *= np.uint64(1099511628211)
        keys ^= p[dy:dy+hh, dx:dx+ww]
    flat = keys.ravel()
    order = np.argsort(flat)
    sorted_keys = flat[order]
    cuts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1])+1, len(order)]
    votes = {}
    for start in cuts[:-1][np.diff(cuts)==2]:
        end = start+2
        a, c = sorted(map(int, order[start:end]))
        y,x = divmod(a,ww); Y,X = divmod(c,ww)
        if max(abs(Y-y),abs(X-x)) < 24:
            continue
        patch = image[y:y+b,x:x+b,:3]
        if np.std(patch.astype(np.float32),axis=(0,1)).mean() < 5:
            continue
        if np.array_equal(patch,image[Y:Y+b,X:X+b,:3]):
            votes.setdefault((Y-y,X-x),[]).append((y,x))
    for (dy,dx), points in votes.items():
        if len(points)<20:
            continue
        coords=np.array(points)
        y,x=coords.min(axis=0); Y,X=coords.max(axis=0)+b-1
        for yy,xx,YY,XX in [(y,x,Y,X),(y+dy,x+dx,Y+dy,X+dx)]:
            t=3
            out[yy:yy+t,xx:XX+1,:3]=[255,0,0]
            out[max(yy,YY-t+1):YY+1,xx:XX+1,:3]=[255,0,0]
            out[yy:YY+1,xx:xx+t,:3]=[255,0,0]
            out[yy:YY+1,max(xx,XX-t+1):XX+1,:3]=[255,0,0]
    return out


def extract_red(image, threshold=25):
    rgb=image[:,:,:3].astype(np.int16)
    r,g,b=rgb.transpose(2,0,1)
    mask=(r-g>threshold)&(r-b>threshold)&(r>60)
    out=image.copy()
    out[:,:,:3]=np.where(mask[:,:,None],image[:,:,:3],255)
    return out


def recover_dark(image, target=0.45):
    rgb=image[:,:,:3].astype(np.float32)/255
    lum=rgb @ np.array([0.2126,0.7152,0.0722],dtype=np.float32)
    positive=lum[lum>0]
    if not positive.size:
        return image.copy()
    level=float(np.median(positive))
    gamma=float(np.clip(np.log(target)/np.log(np.clip(level,0.001,0.999)),0.15,1.0))
    out=image.copy()
    out[:,:,:3]=np.rint(255*np.power(rgb,gamma)).astype(np.uint8)
    return out


class CSIControls(QWidget):
    process_requested=Signal(dict)
    def __init__(self,module_manager,parent=None):
        super().__init__(parent)
        self.module_manager=module_manager
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel('<h3>CSI: SRH | Case #001</h3>'))
        layout.addWidget(QLabel('Criminals lie. Pixels leave traces.'))
        self.selector=QComboBox()
        self.selector.addItems(OPERATIONS)
        layout.addWidget(self.selector)
        self.info=QLabel(); self.info.setWordWrap(True); layout.addWidget(self.info)
        self.parameter=QDoubleSpinBox(); layout.addWidget(self.parameter)
        self.selector.currentIndexChanged.connect(self.update_controls)
        button=QPushButton('Analyze Evidence'); layout.addWidget(button)
        button.clicked.connect(self.apply)
        layout.addStretch()
        self.update_controls(0)
    def update_controls(self,index):
        self.parameter.setVisible(index!=0)
        if index==0:
            self.info.setText('Detect exact duplicated textured regions. Use a PNG, ideally 800-1200 pixels wide.')
        elif index==1:
            self.info.setText('Red dominance threshold: lower values retain more ink.')
            self.parameter.setDecimals(0); self.parameter.setRange(5,100); self.parameter.setSingleStep(5); self.parameter.setValue(25)
        else:
            self.info.setText('Target brightness for automatic gamma correction.')
            self.parameter.setDecimals(2); self.parameter.setRange(0.2,0.7); self.parameter.setSingleStep(0.05); self.parameter.setValue(0.45)
    def apply(self):
        self.process_requested.emit({'operation':self.selector.currentText(),'value':self.parameter.value()})


class CSIImageModule(IImageModule):
    def __init__(self):
        super().__init__(); self._controls_widget=None
    def get_name(self):
        return 'CSI: SRH - Pixel Investigation Unit'
    def get_supported_formats(self):
        return ['png','jpg','jpeg','bmp']
    def create_control_widget(self,parent=None,module_manager=None):
        if self._controls_widget is None:
            self._controls_widget=CSIControls(module_manager,parent)
            self._controls_widget.process_requested.connect(self._handle_processing_request)
        return self._controls_widget
    def _handle_processing_request(self,params):
        if self._controls_widget.module_manager:
            self._controls_widget.module_manager.apply_processing_to_current_image(params)
    def load_image(self,file_path):
        try:
            image=np.asarray(imageio.imread(file_path))
            if image.ndim==2:
                image=np.repeat(image[:,:,None],3,axis=2)
            if image.ndim!=3 or image.shape[2] not in (3,4) or image.dtype!=np.uint8:
                raise ValueError('Use an 8-bit RGB or grayscale photograph.')
            return True,image,{'name':file_path.replace('\\','/').split('/')[-1]},None
        except Exception as e:
            print('CSI image loading error:',e)
            return False,None,{},None
    def process_image(self,image_data,metadata,params):
        image=np.asarray(image_data)
        if image.ndim==3 and image.shape[0]==1 and image.shape[-1] not in (3,4):
            image=image[0]
        if image.ndim==2:
            image=np.repeat(image[:,:,None],3,axis=2)
        if image.ndim!=3 or image.shape[2] not in (3,4) or image.dtype!=np.uint8:
            print('CSI requires an 8-bit photograph.'); return image_data.copy()
        op=params.get('operation')
        if op==OPERATIONS[0]: return copy_move(image)
        if op==OPERATIONS[1]: return extract_red(image,params.get('value',25))
        if op==OPERATIONS[2]: return recover_dark(image,params.get('value',0.45))
        return image.copy()
