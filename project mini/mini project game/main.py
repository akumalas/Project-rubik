from ursina import *
import random

app = Ursina()

# Pengaturan Jendela Game
window.fps_counter.enabled = True
window.exit_button.visible = False

# Membuat Pemain (Kubus)
player = Entity(model='cube', color=color.cyan, scale=(1,1,1), z=0, collider='box')

# Membuat Jalan/Lantai
ground = Entity(model='cube', color=color.gray, scale=(10, 1, 100), z=45, y=-1)

# List untuk menampung rintangan
obstacles = []

def spawn_obstacle():
    # Munculkan rintangan di posisi acak di depan
    x_pos = random.uniform(-4, 4)
    obstacle = Entity(
        model='cube', 
        color=color.red, 
        scale=(1, random.uniform(1, 3), 1), 
        x=x_pos, 
        z=player.z + 30, 
        collider='box'
    )
    obstacles.append(obstacle)
    # Jadwalkan rintangan berikutnya
    invoke(spawn_obstacle, delay=0.5)

spawn_obstacle()

def update():
    # Gerakan pemain ke depan otomatis
    player.z += 10 * time.dt
    
    # Kamera mengikuti pemain
    camera.position = player.position + Vec3(0, 5, -15)
    camera.look_at(player)

    # Kontrol Gerakan Kiri/Kanan
    if held_keys['a'] or held_keys['left arrow']:
        player.x -= 5 * time.dt
    if held_keys['d'] or held_keys['right arrow']:
        player.x += 5 * time.dt

    # Cek Tabrakan
    hit_info = player.intersects()
    if hit_info.hit:
        print("Game Over!")
        player.color = color.black
        application.pause()

    # Gerakkan lantai agar terlihat tidak terbatas (Infinite Loop)
    if player.z > ground.z:
        ground.z += 100

app.run()