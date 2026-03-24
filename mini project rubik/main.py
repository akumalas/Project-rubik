import cv2
import mediapipe as mp
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
import glfw
import time
import random

# --- 1. STRUKTUR DATA KUBUS LENGKAP ---
class RubiksCube:
    def __init__(self):
        self.reset()
        self.gl_colors = [(1,1,1,0.8), (1,1,0,0.8), (1,0,0,0.8), (1,0.5,0,0.8), (0,0,1,0.8), (0,1,0,0.8)]

    def reset(self):
        self.faces = {
            'U': np.full((3, 3), 0), 'D': np.full((3, 3), 1),
            'F': np.full((3, 3), 2), 'B': np.full((3, 3), 3),
            'L': np.full((3, 3), 4), 'R': np.full((3, 3), 5)
        }

    def scramble(self):
        moves = [self.move_U, self.move_U_prime, self.move_D, self.move_D_prime,
                 self.move_R, self.move_R_prime, self.move_L, self.move_L_prime,
                 self.move_F, self.move_F_prime, self.move_M, self.move_M_prime,
                 self.move_E, self.move_E_prime]
        for _ in range(20): random.choice(moves)()

    def rotate_face(self, face): self.faces[face] = np.rot90(self.faces[face], k=-1)
    
    def move_U(self):
        self.rotate_face('U')
        temp = np.copy(self.faces['F'][0, :]); self.faces['F'][0, :] = self.faces['R'][0, :]
        self.faces['R'][0, :] = self.faces['B'][0, :]; self.faces['B'][0, :] = self.faces['L'][0, :]; self.faces['L'][0, :] = temp
    def move_D(self):
        self.rotate_face('D')
        temp = np.copy(self.faces['F'][2, :]); self.faces['F'][2, :] = self.faces['L'][2, :]
        self.faces['L'][2, :] = self.faces['B'][2, :]; self.faces['B'][2, :] = self.faces['R'][2, :]; self.faces['R'][2, :] = temp
    def move_R(self):
        self.rotate_face('R')
        temp = np.copy(self.faces['U'][:, 2]); self.faces['U'][:, 2] = self.faces['F'][:, 2]
        self.faces['F'][:, 2] = self.faces['D'][:, 2]; self.faces['D'][:, 2] = self.faces['B'][::-1, 0]; self.faces['B'][::-1, 0] = temp
    def move_L(self):
        self.rotate_face('L')
        temp = np.copy(self.faces['U'][:, 0]); self.faces['U'][:, 0] = self.faces['B'][::-1, 2]
        self.faces['B'][::-1, 2] = self.faces['D'][:, 0]; self.faces['D'][:, 0] = self.faces['F'][:, 0]; self.faces['F'][:, 0] = temp
    def move_F(self):
        self.rotate_face('F')
        temp = np.copy(self.faces['U'][2, :]); self.faces['U'][2, :] = self.faces['L'][::-1, 2]
        self.faces['L'][::-1, 2] = self.faces['D'][0, :]; self.faces['D'][0, :] = self.faces['R'][:, 0]; self.faces['R'][:, 0] = temp
        
    # --- Sisi Tengah (Middle & Equator) ---
    def move_M(self):
        temp = np.copy(self.faces['U'][:, 1]); self.faces['U'][:, 1] = self.faces['B'][::-1, 1]
        self.faces['B'][::-1, 1] = self.faces['D'][:, 1]; self.faces['D'][:, 1] = self.faces['F'][:, 1]; self.faces['F'][:, 1] = temp
    def move_E(self):
        temp = np.copy(self.faces['F'][1, :]); self.faces['F'][1, :] = self.faces['L'][1, :]
        self.faces['L'][1, :] = self.faces['B'][1, :]; self.faces['B'][1, :] = self.faces['R'][1, :]; self.faces['R'][1, :] = temp

    def move_U_prime(self): 
        for _ in range(3): self.move_U()
    def move_D_prime(self): 
        for _ in range(3): self.move_D()
    def move_R_prime(self): 
        for _ in range(3): self.move_R()
    def move_L_prime(self): 
        for _ in range(3): self.move_L()
    def move_F_prime(self): 
        for _ in range(3): self.move_F()
    def move_M_prime(self): 
        for _ in range(3): self.move_M()
    def move_E_prime(self): 
        for _ in range(3): self.move_E()
        
# --- 2. LOGIKA KONTROL DUA TANGAN ---
class DualHandController:
    def __init__(self):
        self.pinch_threshold = 0.04 
        self.active_node = None
        self.anchor_x = None; self.anchor_y = None
        self.action_cooldown = 0
        self.swipe_dist = 0.04 

    def get_hand_center(self, hand_landmarks):
        return hand_landmarks.landmark[9].x, hand_landmarks.landmark[9].y

    def is_pinching(self, hand_landmarks):
        thumb_tip = hand_landmarks.landmark[4]; index_tip = hand_landmarks.landmark[8]
        dist = np.linalg.norm(np.array([thumb_tip.x, thumb_tip.y, thumb_tip.z]) - 
                               np.array([index_tip.x, index_tip.y, index_tip.z]))
        return dist < self.pinch_threshold, (thumb_tip.x + index_tip.x)/2, (thumb_tip.y + index_tip.y)/2

# --- 3. RENDERING KUBUS 3D & LAYER (PyOpenGL) ---
def draw_background(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); h, w, _ = img_rgb.shape
    glEnable(GL_TEXTURE_2D); texid = glGenTextures(1); glBindTexture(GL_TEXTURE_2D, texid)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, img_rgb)
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0, w, h, 0)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glDisable(GL_DEPTH_TEST); glColor3f(1.0, 1.0, 1.0) 
    glBegin(GL_QUADS); glTexCoord2f(0, 0); glVertex2f(0, 0); glTexCoord2f(1, 0); glVertex2f(w, 0)
    glTexCoord2f(1, 1); glVertex2f(w, h); glTexCoord2f(0, 1); glVertex2f(0, h); glEnd()
    glEnable(GL_DEPTH_TEST); glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glDeleteTextures(1, [texid]); glDisable(GL_TEXTURE_2D)

def draw_foreground(ui_img):
    ui_rgba = cv2.cvtColor(ui_img, cv2.COLOR_BGRA2RGBA); h, w, _ = ui_rgba.shape
    glEnable(GL_TEXTURE_2D); texid = glGenTextures(1); glBindTexture(GL_TEXTURE_2D, texid)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, ui_rgba)
    glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity(); gluOrtho2D(0, w, h, 0)
    glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
    glDisable(GL_DEPTH_TEST); glColor4f(1.0, 1.0, 1.0, 1.0) 
    glBegin(GL_QUADS); glTexCoord2f(0, 0); glVertex2f(0, 0); glTexCoord2f(1, 0); glVertex2f(w, 0)
    glTexCoord2f(1, 1); glVertex2f(w, h); glTexCoord2f(0, 1); glVertex2f(0, h); glEnd()
    glEnable(GL_DEPTH_TEST); glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)
    glDeleteTextures(1, [texid]); glDisable(GL_TEXTURE_2D)

def draw_hand_skeleton(ui_img, hand_landmarks, w, h):
    mp_hands = mp.solutions.hands
    for connection in mp_hands.HAND_CONNECTIONS:
        p1 = hand_landmarks.landmark[connection[0]]; p2 = hand_landmarks.landmark[connection[1]]
        cv2.line(ui_img, (int(p1.x * w), int(p1.y * h)), (int(p2.x * w), int(p2.y * h)), (255, 255, 255, 150), 2)
    for lm in hand_landmarks.landmark:
        cv2.circle(ui_img, (int(lm.x * w), int(lm.y * h)), 4, (200, 200, 200, 255), cv2.FILLED)

def draw_3d_cube(cube):
    size = 1.0; spacing = 0.05; offset = -(3 * size + 2 * spacing) / 2.0 + (size / 2.0) 
    def draw_cubie(colors):
        glBegin(GL_QUADS)
        glColor4fv(cube.gl_colors[colors[2]]); glVertex3f(-0.5,-0.5, 0.5); glVertex3f( 0.5,-0.5, 0.5); glVertex3f( 0.5, 0.5, 0.5); glVertex3f(-0.5, 0.5, 0.5) 
        glColor4fv(cube.gl_colors[colors[3]]); glVertex3f(-0.5,-0.5,-0.5); glVertex3f(-0.5, 0.5,-0.5); glVertex3f( 0.5, 0.5,-0.5); glVertex3f( 0.5,-0.5,-0.5) 
        glColor4fv(cube.gl_colors[colors[0]]); glVertex3f(-0.5, 0.5,-0.5); glVertex3f(-0.5, 0.5, 0.5); glVertex3f( 0.5, 0.5, 0.5); glVertex3f( 0.5, 0.5,-0.5) 
        glColor4fv(cube.gl_colors[colors[1]]); glVertex3f(-0.5,-0.5,-0.5); glVertex3f( 0.5,-0.5,-0.5); glVertex3f( 0.5,-0.5, 0.5); glVertex3f(-0.5,-0.5, 0.5) 
        glColor4fv(cube.gl_colors[colors[4]]); glVertex3f(-0.5,-0.5,-0.5); glVertex3f(-0.5,-0.5, 0.5); glVertex3f(-0.5, 0.5, 0.5); glVertex3f(-0.5, 0.5,-0.5) 
        glColor4fv(cube.gl_colors[colors[5]]); glVertex3f( 0.5,-0.5,-0.5); glVertex3f( 0.5, 0.5,-0.5); glVertex3f( 0.5, 0.5, 0.5); glVertex3f( 0.5,-0.5, 0.5) 
        glEnd()

    glPushMatrix()
    # Menggambar kotak dari titik awal lokal
    for z in range(3):
        for y in range(3):
            for x in range(3):
                cubie_colors = [cube.faces['U'][2-y, x], cube.faces['D'][y, x], cube.faces['F'][2-y, x], 
                                cube.faces['B'][2-y, 2-x], cube.faces['L'][2-y, 2-z], cube.faces['R'][2-y, z]] 
                glPushMatrix()
                glTranslatef(offset + x * (size + spacing), offset + y * (size + spacing), offset + z * (size + spacing))
                draw_cubie(cubie_colors)
                glPopMatrix()
    glPopMatrix()

# --- 4. INTEGRASI OPENGL & OPENCV ---
def main():
    if not glfw.init(): return
    cam_w, cam_h = 800, 600 
    cap = cv2.VideoCapture(1) # 0 atau 1
    
    window = glfw.create_window(cam_w, cam_h, "AR Rubik Holographic Touch", None, None)
    if not window: glfw.terminate(); return
    glfw.make_context_current(window)

    glEnable(GL_DEPTH_TEST); glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glMatrixMode(GL_PROJECTION); gluPerspective(45, (cam_w / cam_h), 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)

    cube = RubiksCube(); controller = DualHandController(); mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

    cube_yaw, cube_pitch, cube_x, cube_y, cube_z = 0, 0, 0.0, 0.0, -12.0
    orbit_hand_label = None; last_btn_press_time = 0
    
    # Titik tengah rubik di layar (Diperbarui dinamis)
    screen_cx, screen_cy = int(cam_w/2), int(cam_h/2)

    while not glfw.window_should_close(window):
        success, img = cap.read()
        if not success: break
        img = cv2.flip(cv2.resize(img, (cam_w, cam_h)), 1); h, w, _ = img.shape
        ui_img = np.zeros((h, w, 4), dtype=np.uint8) 

        # --- UI TOMBOL ACAK & RESET ---
        btn_w, btn_h = 100, 40
        box_acak = (10, h - btn_h - 10, 10 + btn_w, h - 10)
        cv2.rectangle(ui_img, (box_acak[0], box_acak[1]), (box_acak[2], box_acak[3]), (0, 165, 255, 200), -1)
        cv2.putText(ui_img, "ACAK", (box_acak[0] + 15, box_acak[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255, 255), 2)
        box_reset = (w - btn_w - 10, h - btn_h - 10, w - 10, h - 10)
        cv2.rectangle(ui_img, (box_reset[0], box_reset[1]), (box_reset[2], box_reset[3]), (0, 0, 255, 200), -1)
        cv2.putText(ui_img, "RESET", (box_reset[0] + 15, box_reset[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255, 255), 2)

        # --- GRID 9 KOTAK MENGUNCI KE RUBIK ---
        gap = 55 # Jarak antar angka (Sesuaikan jika rubik terlihat lebih besar/kecil)
        nodes = {
            "1": (screen_cx - gap, screen_cy - gap), "2": (screen_cx, screen_cy - gap), "3": (screen_cx + gap, screen_cy - gap),
            "4": (screen_cx - gap, screen_cy),       "5": (screen_cx, screen_cy),       "6": (screen_cx + gap, screen_cy),
            "7": (screen_cx - gap, screen_cy + gap), "8": (screen_cx, screen_cy + gap), "9": (screen_cx + gap, screen_cy + gap)
        }
        node_radius = 20

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); results = hands.process(img_rgb)
        labels_in_frame = [h.classification[0].label for h in results.multi_handedness] if results.multi_handedness else []
        if orbit_hand_label not in labels_in_frame: orbit_hand_label = labels_in_frame[0] if labels_in_frame else None

        hovered_node = None
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label 
                draw_hand_skeleton(ui_img, hand_landmarks, w, h)
                cx_t, cy_t = int(hand_landmarks.landmark[4].x * w), int(hand_landmarks.landmark[4].y * h)
                cx_i, cy_i = int(hand_landmarks.landmark[8].x * w), int(hand_landmarks.landmark[8].y * h)
                pinching, pinch_x, pinch_y = controller.is_pinching(hand_landmarks)

                if time.time() - last_btn_press_time > 0.8: 
                    if box_acak[0] < cx_i < box_acak[2] and box_acak[1] < cy_i < box_acak[3]:
                        cube.scramble(); last_btn_press_time = time.time()
                    elif box_reset[0] < cx_i < box_reset[2] and box_reset[1] < cy_i < box_reset[3]:
                        cube.reset(); cube_x, cube_y, cube_yaw, cube_pitch = 0.0, 0.0, 0, 0; last_btn_press_time = time.time()

                if label == orbit_hand_label:
                    if pinching:
                        cv2.circle(ui_img, (cx_i, cy_i), 12, (0, 0, 255, 255), cv2.FILLED) 
                        cube_x = (pinch_x - 0.5) * 16.0; cube_y = -(pinch_y - 0.5) * 12.0 
                    else:
                        hx, hy = controller.get_hand_center(hand_landmarks)
                        cube_yaw = (hx - 0.5) * 180; cube_pitch = (hy - 0.5) * -180 
                        cv2.circle(ui_img, (int(hx*w), int(hy*h)), 15, (255, 0, 0, 255), cv2.FILLED) 
                else:
                    for name, (nx, ny) in nodes.items():
                        if np.hypot(cx_i - nx, cy_i - ny) < node_radius + 20:
                            hovered_node = name; break

                    if pinching:
                        if controller.active_node is None and hovered_node:
                            controller.active_node = hovered_node
                            controller.anchor_x = pinch_x; controller.anchor_y = pinch_y
                        elif controller.active_node:
                            dx = pinch_x - controller.anchor_x; dy = pinch_y - controller.anchor_y
                            start_px, start_py = nodes[controller.active_node]
                            cv2.line(ui_img, (start_px, start_py), (cx_i, cy_i), (0, 255, 0, 255), 4)

                            if time.time() - controller.action_cooldown > 0.3: 
                                triggered = False
                                
                                if abs(dx) > abs(dy) and abs(dx) > controller.swipe_dist:
                                    if controller.active_node in ["1", "2", "3"]: 
                                        if dx < 0: cube.move_U()
                                        else: cube.move_U_prime()
                                        triggered = True
                                    elif controller.active_node in ["4", "5", "6"]: 
                                        if dx < 0: cube.move_E()
                                        else: cube.move_E_prime()
                                        triggered = True
                                    elif controller.active_node in ["7", "8", "9"]: 
                                        if dx < 0: cube.move_D_prime() # Dibalik agar searah visual usapan jari
                                        else: cube.move_D()
                                        triggered = True

                                elif abs(dy) > abs(dx) and abs(dy) > controller.swipe_dist:
                                    if controller.active_node in ["1", "4", "7"]: 
                                        if dy > 0: cube.move_L()
                                        else: cube.move_L_prime()
                                        triggered = True
                                    elif controller.active_node in ["2", "5", "8"]: 
                                        if dy > 0: cube.move_M()
                                        else: cube.move_M_prime()
                                        triggered = True
                                    elif controller.active_node in ["3", "6", "9"]: 
                                        if dy > 0: cube.move_R_prime() # Dibalik agar searah usapan jari
                                        else: cube.move_R()
                                        triggered = True

                                if triggered:
                                    controller.anchor_x = pinch_x; controller.anchor_y = pinch_y
                                    controller.action_cooldown = time.time()
                    else:
                        controller.active_node = None 

        # Menggambar Holographic Number Grid
        for name, (nx, ny) in nodes.items():
            color = (0, 0, 0, 0) # Transparan
            text_color = (255, 255, 255, 180) # Putih pudar
            if name == controller.active_node: 
                color = (0, 255, 0, 150) # Highlight hijau saat ditarik
                text_color = (255, 255, 255, 255)
            elif name == hovered_node: 
                color = (0, 255, 255, 100) # Highlight kuning saat didekati
                text_color = (255, 255, 255, 255)
            
            cv2.circle(ui_img, (nx, ny), node_radius, color, -1)
            # Outline Teks Hitam agar jelas terbaca di warna apapun
            cv2.putText(ui_img, name, (nx - 8, ny + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0, 255), 4)
            cv2.putText(ui_img, name, (nx - 8, ny + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

        # --- RENDERING OPENGL & MATRIKS PROYEKSI ---
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); glLoadIdentity()
        draw_background(img)

        glPushMatrix()
        glTranslatef(cube_x, cube_y, cube_z)
        
        # MENGUNCI HUD KE POSISI RUBIK SECARA OTOMATIS
        try:
            modelview = glGetDoublev(GL_MODELVIEW_MATRIX)
            projection = glGetDoublev(GL_PROJECTION_MATRIX)
            viewport = glGetIntegerv(GL_VIEWPORT)
            winX, winY, winZ = gluProject(0.0, 0.0, 0.0, modelview, projection, viewport)
            screen_cx = int(winX)
            screen_cy = int(viewport[3] - winY) # Balik koordinat Y karena OpenGL bottom-up
        except: pass

        glRotatef(cube_pitch, 1, 0, 0); glRotatef(cube_yaw, 0, 1, 0)
        draw_3d_cube(cube)
        glPopMatrix()

        draw_foreground(ui_img)

        glfw.swap_buffers(window); glfw.poll_events()

    cap.release(); cv2.destroyAllWindows(); glfw.terminate()

if __name__ == "__main__":
    main()