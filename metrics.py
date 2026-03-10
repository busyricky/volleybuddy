import numpy as np

def angle_3pts(a,b,c):
	"""
	Computes angle ABC (in degrees)
	a,b,c are [x,y] points
	"""

	a = np.array(a)
	b = np.array(b)
	c = np.array(c)

	ba = a - b
	bc = c - b

	cosang = np.dot(ba,bc) / (
		np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
	)

	# we need to clip since float math can have extra decimal points we don't want, like 1.00000001
	cosang = np.clip(cosang, -1.0, 1.0)
	
	angle = np.degrees(np.arccos(cosang))
	return angle



if __name__ == "__main__":
	# testing
	shoulder = [1,0]
	elbow = [0,0]
	wrist = [0,1]

	print("Angle:", angle_3pts(shoulder,elbow,wrist))
