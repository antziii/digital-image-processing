import numpy as np 
import matplotlib.pyplot as plt

from skimage import io,filters,feature,img_as_float

from skimage.util import img_as_ubyte
from skimage.transform import resize

# Helper for binary masks
def to_binarymask(edge_image):
    threshold= filters.threshold_otsu(edge_image)
    binary_mask = edge_image>threshold
    return binary_mask
# Exercise 1
# Load leaf image
leaf=io.imread("leaf.jpg",as_gray=True)
# Use float image
leaf= img_as_float(leaf)

e_roberts= filters.roberts(leaf)
e_prewitt= filters.prewitt(leaf)
e_sobel= filters.sobel(leaf)

#Make binary masks
maskr= to_binarymask(e_roberts)
maskp= to_binarymask(e_prewitt)
masks=to_binarymask(e_sobel)

#Show results
plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(leaf,cmap="gray")
plt.title("Original image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(maskr,cmap="gray")
plt.title("Roberts binary mask")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(maskp,cmap="gray")
plt.title("Prewitt binary mask")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(masks,cmap="gray")
plt.title("Sobel binary mask")
plt.axis("off")

plt.tight_layout()
plt.show()
plt.close("all")

#LoG with sigma 1
s1_smoothed_leaf= filters.gaussian(leaf,sigma=1)
s1_edgeslog= filters.laplace(s1_smoothed_leaf)
# LoG with sigma 3
s3_smoothed_leaf= filters.gaussian(leaf,sigma=3)
s3_edgeslog= filters.laplace(s3_smoothed_leaf)


#Make LoG binary masks
masks1 = to_binarymask(s1_edgeslog)
masks3= to_binarymask(s3_edgeslog)

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(leaf,cmap="gray")
plt.title("Original image")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(masks1, cmap="gray")
plt.title("Laplacian of Gaussian  binary mask with s=1")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(masks3,cmap="gray")
plt.title("Laplacian of Gaussian  binary mask with s=3")
plt.axis("off")

plt.tight_layout()
plt.show()
plt.close("all")

#Canny Test
c1=feature.canny(leaf,sigma=1,low_threshold=0.1,high_threshold=0.2)
c2=feature.canny(leaf,sigma=1,low_threshold=0.2,high_threshold=0.4)
c3=feature.canny(leaf,sigma=2,low_threshold=0.1,high_threshold=0.2)
c4=feature.canny(leaf,sigma=3,low_threshold=0.2,high_threshold=0.4)


plt.figure(figsize=(12,8))

plt.subplot(2,3,1)
plt.imshow(leaf,cmap="gray")
plt.title("Original image")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(c1,cmap="gray")
plt.title("Canny: sigma=1, low=0.1, high=0.2")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(c2,cmap="gray")
plt.title("Canny: sigma=1, low=0.2, high=0.4")
plt.axis("off")

plt.subplot(2,3,5)
plt.imshow(c3,cmap="gray")
plt.title("Canny: sigma=2, low=0.1, high=0.2")
plt.axis("off")

plt.subplot(2,3,6)
plt.imshow(c4,cmap="gray")
plt.title("Canny: sigma=3, low=0.2, high=0.4")
plt.axis("off")

plt.tight_layout()
plt.show()
plt.close("all")

#Select the best Canny binary mask
bestone=c3

#Show it
plt.figure(figsize=(6,4))
plt.imshow(bestone,cmap="gray")
plt.title("Best Canny mask: sigma=2, low=0.1, high=0.2")
plt.axis("off")
plt.tight_layout()
plt.show()
plt.close("all")

#Exercise 2
#Load images
airplane= io.imread("airplane.jpg",as_gray=True)
bridge= io.imread("bridge.jpg",as_gray=True)

#Convert to 8-bit 
airplane= img_as_ubyte(airplane)
bridge= img_as_ubyte(bridge)

#histogram and probabilities
def compute_hist_and_prob(image):
    #Compute histogram for gray lev 
    histogram, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    pixels=image.size #total pixels
    probabilities= histogram/pixels #Compute probabilities
    return histogram,probabilities

#entropy 
def comp_entropy(probabilities):
    entropy= 0
    for p in probabilities:
        if p>0:
            entropy += -p*np.log2(p)
    return entropy


def process_info(image, image_name):
    histogram, probabilities = compute_hist_and_prob(image)
    entropy = comp_entropy(probabilities)

    print("\nImage:", image_name)
    print("Entropy:", entropy)
    print("Lower bound of average codeword length:", entropy)

    # Display histogram
    plt.figure(figsize=(8, 4))
    plt.bar(range(256), histogram)
    plt.title("Brightness histogram - " + image_name)
    plt.xlabel("Gray level")
    plt.ylabel("Number of pixels")
    plt.tight_layout()
    plt.show()
    plt.close("all")

    return histogram, probabilities, entropy

#Run for both images
hist_airplane, prob_airplane, entropy_airplane = process_info(
    airplane, "airplane.jpg"
)
hist_bridge, prob_bridge, entropy_bridge = process_info(
    bridge, "bridge.jpg"
)

#Exercise 2B - Huffman 
def build_huffman_codes(probabilities):
    nodes=[]
    for gray_level, probability in enumerate(probabilities):
        if probability > 0:
            nodes.append({
                "symbol": gray_level,
                "probability": probability,
                "left": None,
                "right": None
            })

    # Build tree
    while len(nodes) > 1:
        # Sort nodes based on probability
        nodes = sorted(nodes, key=lambda x: x["probability"])

        # Take the two nodes with the smallest probabilities
        left = nodes.pop(0)
        right = nodes.pop(0)

        parent={
            "symbol": None,
            "probability": left["probability"] + right["probability"],
            "left": left,
            "right": right
        }
        nodes.append(parent)

    root = nodes[0]
    codes = {}

     #Give 0 and 1 codes
    def assign_codes(node, current_code):
        if node["symbol"] is not None:
            codes[node["symbol"]] = current_code
            return

        assign_codes(node["left"], current_code + "0")
        assign_codes(node["right"], current_code + "1")

    assign_codes(root, "")

    return codes


#Average code length
def compute_avg_length(codes, probabilities):
    average_lgth = 0
    for symbol, code in codes.items():
        average_lgth += probabilities[symbol] * len(code)

    return average_lgth

#Huffman inf for one image
def process_huffman(image_name, probabilities):
    codes = build_huffman_codes(probabilities)
    average_lgth = compute_avg_length(codes, probabilities)

    # Original has 8 bits per pixel
    comp = 8/average_lgth
    print("\nHuffman coding for:", image_name)
    print("First five Huffman codewords:")

    for symbol in sorted(codes.keys())[:5]:
        print("Gray level:", symbol, "Code:", codes[symbol])

    print("Average codeword length:", average_lgth)
    print("Compression ratio:", comp)

    return codes, average_lgth, comp


#Run Huffman 
codes_airplane, avg_len_airplane, cr_huffman_airplane = process_huffman(
    "airplane.jpg",
    prob_airplane
)

codes_bridge, avg_len_bridge, cr_huffman_bridge = process_huffman(
    "bridge.jpg",
    prob_bridge
)

#Exercise 2C- RLE
def make_binary(image):
    threshold=filters.threshold_otsu(image)
    binary=image > threshold
    return binary

def rle(image):
    pixels= image.flatten()
    result=[]

    value= pixels[0]
    count= 1

    for p in pixels[1:]:
        if p==value:
            count+= 1
        else:
            result.append((value, count))
            value=p
            count=1

    # Add last pair
    result.append((value,count))
    return result


def rle_info(image, name):
    #First make it binary 
    binary=make_binary(image)

    # Run RLE
    codes=rle(binary)

    #Binary im size
    original_bits=binary.size

    # 1 bit for value + 16 bits for count
    rle_bits=len(codes)*17
    ratio= original_bits/rle_bits

    print("\nRLE for binary image:", name)
    print("Pixels:", binary.size)
    print("Runs:", len(codes))
    print("Original binary bits:", original_bits)
    print("RLE bits:", rle_bits)
    print("RLE compression ratio:", ratio)
    return binary, codes, ratio

#Run RLE to both images
binary_airplane, rle_airplane, rle_ratio_airplane = rle_info(airplane, "airplane.jpg")
binary_bridge, rle_bridge, rle_ratio_bridge = rle_info(bridge, "bridge.jpg")

#Exercise 3
#Load images
leaf3= io.imread("leaf.jpg",as_gray=True)
parking= io.imread("parking-lot.jpg", as_gray=True)
xray= io.imread("X-ray.jpeg",as_gray=True)

#Convert to float
leaf3 = img_as_float(leaf3)
parking = img_as_float(parking)
xray = img_as_float(xray)

#LBP plot
def show_lbp(image, name, points, radius):
    image_u8= img_as_ubyte(image)
    lbp_image= feature.local_binary_pattern(
        image_u8,P=points,R=radius,method="uniform" 
    )
    plt.figure(figsize=(8, 4))
    plt.subplot(1,2,1)
    plt.imshow(image,cmap="gray")
    plt.title(name)
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.imshow(lbp_image,cmap="gray")
    plt.title("LBP: P=" + str(points) + ", R=" + str(radius))
    plt.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close("all")

    return lbp_image

#LBP tests
lbp_l1 = show_lbp(leaf3, "leaf.jpg", points=8, radius=1)
lbp_l2 = show_lbp(leaf3, "leaf.jpg", points=16, radius=2)

lbp_p1 = show_lbp(parking, "parking-lot.jpg", points=8, radius=1)
lbp_p2 = show_lbp(parking, "parking-lot.jpg", points=16, radius=2)

lbp_x1 = show_lbp(xray, "X-ray.jpeg", points=8, radius=1)
lbp_x2 = show_lbp(xray, "X-ray.jpeg", points=16, radius=2)

#Exercise 3B-HOG
def show_hog(image, name, pixels_cell, cells_block):
    hog_val,hog_im = feature.hog(
        image, orientations=9, pixels_per_cell=(pixels_cell, pixels_cell), cells_per_block=(cells_block, cells_block),
        visualize=True,
        feature_vector=True
    )
    # Show original and HOG 
    plt.figure(figsize=(8, 4))

    plt.subplot(1,2,1)
    plt.imshow(image,cmap="gray")
    plt.title(name)
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.imshow(hog_im, cmap="gray")
    plt.title("HOG: cell="+str(pixels_cell)+",block="+str(cells_block))
    plt.axis("off")

    plt.tight_layout()
    plt.show()
    plt.close("all")
    return hog_val

#HOG tests 
hog_l1 = show_hog(leaf3, "leaf.jpg", pixels_cell=8, cells_block=2)
hog_l2 = show_hog(leaf3, "leaf.jpg", pixels_cell=16, cells_block=2)

hog_p1 = show_hog(parking, "parking-lot.jpg", pixels_cell=8, cells_block=2)
hog_p2 = show_hog(parking, "parking-lot.jpg", pixels_cell=16, cells_block=2)

hog_x1 = show_hog(xray, "X-ray.jpeg", pixels_cell=8, cells_block=2)
hog_x2 = show_hog(xray, "X-ray.jpeg", pixels_cell=16, cells_block=2)

#Exercise 3C
#Same size for comparison 
leaf_r = resize(leaf3, (256, 256))
parking_r = resize(parking, (256, 256))
xray_r = resize(xray, (256, 256))


#LBP vector
def lbp_vector(image, points=16, radius=2):
    image_u8 = img_as_ubyte(image)

    lbp_img = feature.local_binary_pattern(
        image_u8,
        P=points,
        R=radius,
        method="uniform"
    )
    hist, _ = np.histogram(
        lbp_img.ravel(),
        bins=points + 2,
        range=(0, points + 2)
    )
    hist = hist.astype(float)
    hist = hist / hist.sum()

    return hist
#HOG vector
def hog_vector(image, cell=16, block=2):
    hog_vec = feature.hog(
        image,
        orientations=9,
        pixels_per_cell=(cell, cell),
        cells_per_block=(block, block),
        visualize=False,
        feature_vector=True
    )

    return hog_vec
def distance(v1, v2):
    return np.linalg.norm(v1 - v2)

lbp_leaf = lbp_vector(leaf_r)
lbp_parking = lbp_vector(parking_r)
lbp_xray = lbp_vector(xray_r)
hog_leaf = hog_vector(leaf_r)
hog_parking = hog_vector(parking_r)
hog_xray = hog_vector(xray_r)

print("\nExercise 3C - LBP distances")
print("leaf - parking:", distance(lbp_leaf, lbp_parking))
print("leaf - xray:", distance(lbp_leaf, lbp_xray))
print("parking - xray:", distance(lbp_parking, lbp_xray))
print("\nExercise 3C - HOG distances")
print("leaf - parking:", distance(hog_leaf, hog_parking))
print("leaf - xray:", distance(hog_leaf, hog_xray))
print("parking - xray:", distance(hog_parking, hog_xray))
# Exercise 4A
def show_hog4(image,cell,block):
    hog_vec, hog_img = feature.hog(
        image,
        orientations=9,
        pixels_per_cell=(cell, cell),
        cells_per_block=(block, block),
        visualize=True,
        feature_vector=True
    )
    #Show HOG
    plt.figure(figsize=(8,4))

    plt.subplot(1,2,1)
    plt.imshow(image,cmap="gray")
    plt.title("parking-lot.jpg")
    plt.axis("off")
    plt.subplot(1,2,2)
    plt.imshow(hog_img,cmap="gray")
    plt.title("HOG: cell="+ str(cell) + ", block=" + str(block))
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close("all")

    print("\nHOG for parking-lot.jpg")
    print("cell =", cell, "block =", block)
    print("Feature vector length:", len(hog_vec))
    print("Feature vector:")
    print(hog_vec)
    return hog_vec

#HOG combinations
hog_1 = show_hog4(parking, cell=8, block=2)
hog_2 = show_hog4(parking, cell=8, block=3)
hog_3 = show_hog4(parking, cell=16, block=2)
hog_4 = show_hog4(parking, cell=16, block=3)

#Exercise 4B 
#X-ray image
xray_pyr = xray

#Gaussian pyramid
gaussian_pyr = [xray_pyr]

for i in range(3):
    #Reduce image size by half
    smaller= resize(
        gaussian_pyr[-1],
        (gaussian_pyr[-1].shape[0]// 2,gaussian_pyr[-1].shape[1]//2),
        anti_aliasing=True
    )
    gaussian_pyr.append(smaller)

#Show Gaussian pyramid
plt.figure(figsize=(12, 4))
for i in range(4):
    plt.subplot(1, 4, i + 1)
    plt.imshow(gaussian_pyr[i], cmap="gray")
    plt.title("Gaussian level " + str(i))
    plt.axis("off")
plt.tight_layout()
plt.show()
plt.close("all")


#Laplacian pyramid
lpyramid = []
for i in range(3):
    # Resize next Gaussian level back to current level size
    expanded=resize(
        gaussian_pyr[i+1],
        gaussian_pyr[i].shape,
        anti_aliasing=True
    )
    laplacian = gaussian_pyr[i]-expanded
    lpyramid.append(laplacian)

#Last level is the smallest Gaussian image
lpyramid.append(gaussian_pyr[-1])
#Show Laplacian pyramid
plt.figure(figsize=(12, 4))
for i in range(4):
    plt.subplot(1,4,i+1)
    plt.imshow(lpyramid[i], cmap="gray")
    plt.title("Laplacian level " + str(i))
    plt.axis("off")

plt.tight_layout()
plt.show()
plt.close("all")