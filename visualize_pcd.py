import open3d as o3d 
def main():
    pcd_path = "/home/robot3/data/dataset_20241105_22:23:02/exps/exp1 2024-11-07 17:18:03/final_pcd.ply"
    pcd = o3d.io.read_point_cloud(pcd_path)
    o3d.visualization.draw_geometries([pcd])

if __name__ == "__main__":
    main()