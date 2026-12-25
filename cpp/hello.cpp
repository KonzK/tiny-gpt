#include <iostream>
#include <vector>

using namespace std;  

int main(){
    vector<float> a = {1.5, 2.5, 3.0};
    float sum = 0;
    for(int i = 0; i < 3; i++){
        sum += a[i];
    } 
    cout << sum << endl;

    return 0;
}